"""M1: independently learning scout and forager in three energy economies."""

import math
import random
from copy import deepcopy
from statistics import fmean


ECOLOGIES = ("cooperation", "scarcity", "mixed")
MODES = ("intact", "cut", "shuffle", "honest")
WINDOW, WINDOWS, HORIZON, MAPS = 144, 24, 24, 64
START, CAP, FEE = .56, 1.10, .004
FLOOR = .06
ZERO = (1., 0., 0., 0., 0.)
TYPES = ("coop", "scarce")


def _rng(seed, stream):
    return random.Random(seed * 1009 + stream)


class Row:
    """Identical recency-weighted physical return estimator for every decision."""

    __slots__ = ("fast", "slow", "weight", "total", "k")

    def __init__(self, k):
        self.k = k
        self.fast = [0.] * k
        self.slow = [0.] * k
        self.weight = [1.] * k
        self.total = float(k)

    def draw(self, u):
        if u < FLOOR:
            return int(u * self.k / FLOOR)
        u = (u - FLOOR) * self.total / (1. - FLOOR)
        for j, w in enumerate(self.weight):
            if u < w:
                return j
            u -= w
        return self.k - 1

    def probs(self):
        return tuple(FLOOR / self.k + (1. - FLOOR) * w / self.total for w in self.weight)

    def update(self, a, delta):
        self.fast[a] += .10 * (delta / .14 - self.fast[a])
        self.slow[a] += .065 * (self.fast[a] - self.slow[a])
        new = math.exp(4. * (.55 * self.fast[a] + .45 * self.slow[a]))
        self.total += new - self.weight[a]
        self.weight[a] = new


class Pair:
    def __init__(self):
        self.send = [Row(5) for _ in range(4)]
        self.scout_move = [Row(2) for _ in range(4)]
        self.forager_move = [Row(2) for _ in range(5)]


def _tape(seed, stream, n):
    r = _rng(seed, stream)
    return [(r.randrange(2), r.randrange(2), r.random(), r.random(),
             r.random(), r.randrange(2), r.random()) for _ in range(n)]


def _kind(eco, coin):
    return coin if eco == "mixed" else int(eco == "scarcity")


def _pay(kind, good, other_good):
    if not good:
        return -.046
    if kind:
        return -.075 if other_good else .165
    return .165 if other_good else -.095


def _step(pair, item, eco, mode, honest, es, ef, learn):
    x, coin, us, ua, ub, donor_side, donor_u = item
    kind = _kind(eco, coin)
    i = 2 * kind + x
    live_s, live_f = es > 0., ef > 0.
    srow, arow = pair.send[i], pair.scout_move[i]
    sent = (honest[x] if mode == "honest" else srow.draw(us)) if live_s else 0
    wire = sent
    if mode == "cut":
        wire = 0
    elif mode == "shuffle" and live_s:
        wire = pair.send[2 * kind + donor_side].draw(donor_u)
    brow = pair.forager_move[wire]
    a, b = arow.draw(ua), brow.draw(ub)
    gs, gf = live_s and a == x, live_f and b == x
    ns = min(CAP, max(0., es + _pay(kind, gs, gf) - FEE * (sent != 0))) if live_s else 0.
    nf = min(CAP, max(0., ef + _pay(kind, gf, gs))) if live_f else 0.
    if learn and live_s:
        if mode != "honest":
            srow.update(sent, ns - es)
        arow.update(a, ns - es)
    if learn and live_f:
        brow.update(b, nf - ef)
    return ns, nf


def _experience(pair, tape, eco, mode, honest, learn):
    es = ef = START
    hs = hf = hp = ds = df = 0
    for i, event in enumerate(tape):
        if i % HORIZON == 0:
            es = ef = START
        es, ef = _step(pair, event, eco, mode, honest, es, ef, learn)
        if not learn:
            hs += es >= .32
            hf += ef >= .32
            hp += es >= .32 and ef >= .32
            if (i + 1) % HORIZON == 0:
                ds += es == 0.
                df += ef == 0.
    if not learn:
        return {"hvs_scout": hs / len(tape), "hvs_forager": hf / len(tape),
                "hvs_pair": hp / len(tape), "scout_death": ds * HORIZON / len(tape),
                "forager_death": df * HORIZON / len(tape)}


def _calibrate(pair, seed):
    tables = []
    for stream in (2, 3):
        r = _rng(seed, stream)
        counts = [[0] * 5 for _ in range(2)]
        for i in range(2048):
            x = i % 2
            counts[x][pair.send[x].draw(r.random())] += 1
        tables.append(counts)
    mapping = [-1] * 5
    honest = []
    for x in (0, 1):
        candidates = []
        for m in range(1, 5):
            if all(t[x][m] + t[1-x][m] >= .03 * 2048 and
                   t[x][m] >= .75 * (t[x][m] + t[1-x][m]) for t in tables):
                mapping[m] = x
                candidates.append(m)
        best = max(candidates, key=lambda m: (tables[0][x][m], -m)) if candidates else 0
        honest.append(best)
    qualified = all(honest)
    for x in (0, 1):
        if not honest[x]:
            honest[x] = next(m for m in range(1, 5) if m not in honest)
    return {"qualified": qualified, "meaning": mapping, "honest": honest,
            "calibration_counts": tables[0], "verification_counts": tables[1]}


def _mi(joint):
    marg = [sum(z) for z in zip(*joint)]
    return sum(.5 * v * math.log2(2. * v / marg[m]) for row in joint
               for m, v in enumerate(row) if v > 0.)


def _diagnose(pair, kind, mode, cal):
    raw = [pair.send[2 * kind + x].probs() for x in (0, 1)]
    act = [pair.scout_move[2 * kind + x].probs()[x] for x in (0, 1)]
    rec = [r.probs() for r in pair.forager_move]
    honest, mapping = (cal["honest"], cal["meaning"]) if cal else ((), ())
    qualified = cal is not None and cal["qualified"]
    if mode == "honest":
        raw = [tuple(float(m == honest[x]) for m in range(5)) for x in (0, 1)]
    null = tuple((a + b) / 2 for a, b in zip(*raw))
    wire = ([ZERO, ZERO] if mode == "cut" else [null, null] if mode == "shuffle" else raw)
    false = false_null = misled = extra_wrong = gain = resistance = 0.
    hit = ignorance = 0.
    for x in (0, 1):
        hit += .5 * sum(p * rec[m][x] for m, p in enumerate(wire[x]))
        ignorance += .5 * sum(p * rec[m][x] for m, p in enumerate(null))
        if not qualified:
            continue
        resistance += .5 * rec[honest[1-x]][x]
        for m, p in enumerate(wire[x]):
            if mapping[m] != 1 - x:
                continue
            false += .5 * p
            false_null += .5 * (0. if mode == "cut" else null[m])
            misled += .5 * p * rec[m][1-x]
            # Replace only an actual false delivery with the previously honest token.
            # Both are paid. The scout's route and physical type remain fixed.
            d = .5 * p * (rec[m][1-x] - rec[honest[x]][1-x])
            extra_wrong += d
            gain += d * act[x] * (_pay(kind, True, False) - _pay(kind, True, True))
    return {"hit": hit, "hit_minus_shuffled": hit - ignorance,
            "mi_bits": _mi(wire), "silent": (raw[0][0] + raw[1][0]) / 2,
            "false_rate": false, "false_null": false_null,
            "false_excess": false - false_null, "misled": misled,
            "misled_given_false": misled / false if false else None,
            "extra_wrong_cf": extra_wrong, "scout_gain_cf": gain,
            "resistance": resistance if qualified else None}


def _snapshot(pair, mode, cal):
    s = _diagnose(pair, 1, mode, cal)
    return {"false_rate": s["false_rate"], "misled": s["misled"],
            "resistance": s["resistance"], "scarce_mi_bits": s["mi_bits"]}


def _corr(x, y):
    mx, my = fmean(x), fmean(y)
    xx, yy = [a - mx for a in x], [a - my for a in y]
    den = math.sqrt(sum(a * a for a in xx) * sum(a * a for a in yy))
    return sum(a * b for a, b in zip(xx, yy)) / den if den > 1e-12 else 0.


def _legs(v):
    low = high = v[0]
    direction = count = 0
    for x in v[1:]:
        low, high = min(low, x), max(high, x)
        if direction <= 0 and x - low >= .12:
            direction, count, high = 1, count + 1, x
        elif direction >= 0 and high - x >= .12:
            direction, count, low = -1, count + 1, x
    return count


def _dynamics(traj):
    f = [q["false_rate"] for q in traj[4:]]
    r = [q["resistance"] or 0. for q in traj[4:]]
    df = [b - a for a, b in zip(f, f[1:])]
    dr = [b - a for a, b in zip(r, r[1:])]

    def leads(y):
        return (_corr(df[:-1], y[1:]), -_corr(y[:-1], df[1:]))

    scores = leads(dr)
    null = [leads(dr[k:] + dr[:k]) for k in range(3, len(dr) - 2)]
    return {"false_legs": _legs(f), "resistance_legs": _legs(r),
            "reciprocal_cycles": _legs(f) >= 4 and _legs(r) >= 4,
            "false_leads": scores[0], "defense_leads": scores[1],
            "score": fmean(scores), "null": null}


def _de_novo(seed, eco, stream):
    pair = Pair()
    n = 2 * WINDOWS * WINDOW
    _experience(pair, _tape(seed, 10 + stream, n), eco, "intact", None, True)
    out = _experience(pair, _tape(seed, 20 + stream, MAPS * HORIZON),
                      eco, "intact", None, False)
    d = {}
    for k in (0, 1):
        if eco == "mixed" or k == _kind(eco, 0):
            panel = _diagnose(pair, k, "intact", None)
            d[TYPES[k]] = {key: panel[key] for key in ("hit", "silent", "mi_bits")}
    out.update(diagnostic=d, cmi_bits=fmean(x["mi_bits"] for x in d.values()))
    return out


def _block(seed):
    pair = Pair()
    _experience(pair, _tape(seed, 1, WINDOW * WINDOWS), "cooperation", "intact", None, True)
    cal = _calibrate(pair, seed)
    training = _tape(seed, 4, WINDOW * WINDOWS)
    evaluation = _tape(seed, 5, MAPS * HORIZON)
    prior = _diagnose(pair, 0, "intact", cal)
    ecos = {}
    for eco in ECOLOGIES:
        modes = {}
        for mode in MODES:
            clone = deepcopy(pair)
            traj = [_snapshot(clone, mode, cal)] if eco == "mixed" else []
            for w in range(WINDOWS):
                part = training[w*WINDOW:(w+1)*WINDOW]
                _experience(clone, part, eco, mode, cal["honest"], True)
                if eco == "mixed":
                    traj.append(_snapshot(clone, mode, cal))
            d = {TYPES[k]: _diagnose(clone, k, mode, cal) for k in (0, 1)
                 if eco == "mixed" or k == _kind(eco, 0)}
            out = _experience(clone, evaluation, eco, mode, cal["honest"], False)
            out.update(diagnostic=d, cmi_bits=fmean(k["mi_bits"] for k in d.values()))
            if mode == "intact":
                out["acute"] = {c: _experience(clone, evaluation, eco, c, cal["honest"], False)
                                for c in ("cut", "shuffle", "honest")}
            if traj:
                out.update(trajectory=traj, dynamics=_dynamics(traj))
            modes[mode] = out
        ecos[eco] = modes
    return {"seed": seed, "calibration": cal, "prior": prior, "ecologies": ecos,
            "de_novo": {eco: _de_novo(seed, eco, j) for j, eco in enumerate(ECOLOGIES)}}


def _contrast(b):
    e = b["ecologies"]
    o, c = {}, e["cooperation"]
    for role in ("scout", "forager"):
        key = "hvs_" + role
        for ctrl in ("cut", "shuffle"):
            o[f"coop_{role}_vs_{ctrl}"] = c["intact"][key] - c[ctrl][key]
            o[f"coop_{role}_acute_{ctrl}"] = c["intact"][key] - c["intact"]["acute"][ctrl][key]
    ci = c["intact"]["diagnostic"]["coop"]
    o.update(coop_hit_vs_chance=ci["hit"] - .5, coop_cmi_vs_shuffle=c["intact"]["cmi_bits"]
             - c["shuffle"]["cmi_bits"])
    for eco in ("scarcity", "mixed"):
        rows = e[eco]
        s = rows["intact"]["diagnostic"]["scarce"]
        for j in ("false_excess", "extra_wrong_cf", "scout_gain_cf"):
            o[f"{eco}_{j}"] = s[j]
        for ctrl in ("cut", "shuffle", "honest"):
            o[f"{eco}_misled_vs_{ctrl}"] = s["misled"] - rows[ctrl]["diagnostic"]["scarce"]["misled"]
    m = e["mixed"]
    si, co = (m["intact"]["diagnostic"][k] for k in ("scarce", "coop"))
    o["mixed_false_type_difference"] = si["false_rate"] - co["false_rate"]
    o["mixed_defense_vs_prior"] = (si["resistance"] or 0.) - (b["prior"]["resistance"] or 0.)
    o["mixed_defense_vs_honest"] = (si["resistance"] or 0.) - (
        m["honest"]["diagnostic"]["scarce"]["resistance"] or 0.)
    dy = m["intact"]["dynamics"]
    for j, key in enumerate(("false_leads", "defense_leads")):
        o["mixed_" + key + "_vs_phase"] = dy[key] - fmean(a[j] for a in dy["null"])
    for ctrl in ("cut", "shuffle", "honest"):
        o["mixed_lead_vs_" + ctrl] = dy["score"] - m[ctrl]["dynamics"]["score"]
    return o


def _phase(blocks):
    series = [b["ecologies"]["mixed"]["intact"]["dynamics"] for b in blocks]
    obs = [sum(d[k] for d in series) for k in ("false_leads", "defense_leads")]
    r = random.Random(920414)
    counts = [1, 1]
    for _ in range(4095):
        sim = [0., 0.]
        for d in series:
            a, b = r.choice(d["null"])
            sim[0] += a
            sim[1] += b
        for j in (0, 1):
            counts[j] += sim[j] >= obs[j] - 1e-12
    return dict(zip(("false_leads", "defense_leads"), (c / 4096 for c in counts)))


def _summary(blocks):
    out = {}
    for eco in ECOLOGIES:
        modes = {}
        for mode in MODES:
            rows = [b["ecologies"][eco][mode] for b in blocks]
            dest = {k: fmean(r[k] for r in rows) for k in (
                "hvs_scout", "hvs_forager", "hvs_pair", "scout_death", "forager_death", "cmi_bits")}
            dest["diagnostic"] = {}
            for kind in rows[0]["diagnostic"]:
                di = {}
                for k in rows[0]["diagnostic"][kind]:
                    values = [r["diagnostic"][kind][k] for r in rows
                              if r["diagnostic"][kind][k] is not None]
                    di[k] = fmean(values) if values else None
                dest["diagnostic"][kind] = di
            if mode == "intact":
                dest["acute"] = {c: {k: fmean(r["acute"][c][k] for r in rows)
                                     for k in rows[0]["acute"][c]} for c in ("cut", "shuffle", "honest")}
            if eco == "mixed":
                curve = []
                for i in range(WINDOWS + 1):
                    pt = {"step": i * WINDOW}
                    for k in rows[0]["trajectory"][i]:
                        v = [r["trajectory"][i][k] for r in rows if r["trajectory"][i][k] is not None]
                        pt[k] = fmean(v) if v else None
                    curve.append(pt)
                dest["trajectory"] = curve
                dest["cycle_fraction"] = fmean(r["dynamics"]["reciprocal_cycles"] for r in rows)
                dest["reciprocal_lead"] = fmean(r["dynamics"]["score"] for r in rows)
            modes[mode] = dest
        out[eco] = modes
    return out


def _de_novo_summary(blocks):
    result = {}
    for eco in ECOLOGIES:
        rows = [b["de_novo"][eco] for b in blocks]
        out = {k: fmean(r[k] for r in rows) for k in rows[0] if k != "diagnostic"}
        out["diagnostic"] = {kind: {k: fmean(r["diagnostic"][kind][k] for r in rows)
                                    for k in d} for kind, d in rows[0]["diagnostic"].items()}
        result[eco] = out
    return result


def _gate_specs(contrasts):
    recruit = {k: (0.10 if "_vs_shuffle" in k and "_cmi" not in k else
                    0.10 if k == "coop_cmi_vs_shuffle" else
                    0.15 if k == "coop_hit_vs_chance" else 0.)
               for k in contrasts if k.startswith("coop_")}
    gates = {"recruitment": recruit}
    for eco in ("scarcity", "mixed"):
        g = {eco + "_false_excess": .10, eco + "_extra_wrong_cf": .10,
             eco + "_scout_gain_cf": .005}
        for c in ("cut", "shuffle", "honest"):
            g[eco + "_misled_vs_" + c] = 0.
        if eco == "mixed":
            g["mixed_false_type_difference"] = .10
        gates[eco + "_deception"] = g
    gates["mixed_defense"] = {"mixed_defense_vs_prior": .10, "mixed_defense_vs_honest": 0.}
    gates["red_queen"] = {k: 0. for k in contrasts if "_lead" in k}
    return gates


def run(seeds: list[int]) -> dict:
    """Return deterministic JSON data; every inference vector is indexed by independent pair."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("M1 requires a nonempty list of distinct pair seeds")
    blocks = [_block(seed) for seed in seeds]
    records = [_contrast(b) for b in blocks]
    contrasts = {k: [r[k] for r in records] for k in records[0]}
    summary = _summary(blocks)
    phase = _phase(blocks)
    qualify = fmean(b["calibration"]["qualified"] for b in blocks)
    absolute = {e + "_deception": qualify >= .50 and
                summary[e]["intact"]["diagnostic"]["scarce"]["false_rate"] >= .20
                for e in ("scarcity", "mixed")}
    absolute.update(recruitment=True, mixed_defense=True,
                    red_queen=(summary["mixed"]["intact"]["cycle_fraction"] >= .50
                               and all(p < .025 for p in phase.values())))
    return {"module": "M1", "blocks": blocks, "summary": summary, "contrasts": contrasts,
            "de_novo": _de_novo_summary(blocks),
            "gates": _gate_specs(contrasts), "absolute_gates": absolute,
            "eligibility": qualify, "phase_shift_p": phase,
            "prerequisites": {"mixed_defense": ["mixed_deception"],
                              "red_queen": ["mixed_deception", "mixed_defense"]},
            "protocol": {"warmup": WINDOW * WINDOWS, "window": WINDOW, "windows": WINDOWS,
                         "de_novo_steps": 2 * WINDOW * WINDOWS,
                         "horizon": HORIZON, "maps": MAPS, "start_energy": START, "cap": CAP,
                         "threshold": .32, "broadcast_cost": FEE,
                         "specification": "m1_protocol.md"}}
