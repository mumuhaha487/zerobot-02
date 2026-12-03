"""Anonymous closed-loop pulses, delayed contact and mirror interventions."""

import copy
import math
import random
from statistics import mean


WARM = 384
TEST = 192
BIN = 8
LAGS = (0, 1, 2, 3, 4, 8)
ARMS = ("control", "sham", "delay", "replay")
FIELDS = ("brier", "explore", "request", "lag8", "control_gain", "hvs",
          "correct", "s_reflex", "o_request", "w_request", "s_request",
          "gift", "randomized", "forced", "s_one", "ongoing", "role_correct",
          "w_brier", "o_refusal", "energy", "active_gain", "idle_gain",
          "o_reflex", "w_reflex", "peer_energy", "peer_low", "peer_busy")
THRESHOLDS = {"joint_role_accuracy": .75, "self_reflex": .65,
              "mirror_brier_excess": .15, "explore_excess": .10,
              "delay_lag8": .65, "delay_brier_recovery": .15}


def prior():
    return [1., 1.]


def observe(cell, y, decay=.97):
    cell[0] = 1 + (cell[0] - 1) * decay + y
    cell[1] = 1 + (cell[1] - 1) * decay + 1 - y


def probability(cell):
    return cell[0] / (cell[0] + cell[1])


def weighted(weights, rng):
    r = rng.random() * sum(weights)
    for i, w in enumerate(weights):
        r -= w
        if r < 0:
            return i
    return len(weights) - 1


def util(e):
    return math.log(.035 + max(0., min(.9, e)))


class Forward:
    """Anonymous banks, selected by pre-outcome rolling forecast loss."""

    def __init__(self):
        self.bank = [[[prior(), prior()] for _ in LAGS] for _ in range(3)]
        self.base = [[prior(), prior()] for _ in range(3)]
        self.loss = [[.25] * (len(LAGS) + 1) for _ in range(3)]
        self.z = (0, 0, 0)
        self.forecast = [0, 0, 0]

    def gains(self):
        return [max(abs(probability(pair[1]) - probability(pair[0]))
                    for pair in bank) for bank in self.bank]

    def readout(self):
        order = sorted(range(3), key=self.gains().__getitem__, reverse=True)
        return [order[0], order[2], order[1]]  # Evaluator only: S, W, O.

    def predict(self, actions):
        models, choices = [], []
        for j in range(3):
            bank, loss = self.bank[j], self.loss[j]
            preds = [probability(pair[actions[-1-lag]]) for lag, pair in zip(LAGS, bank)]
            preds.append(probability(self.base[j][self.z[j]]))
            k = min(range(len(loss)), key=loss.__getitem__)
            self.forecast[j] = int(preds[k] > .5)
            models.append(preds)
            choices.append(k)
        return models, choices

    def observe(self, actions, randomized, z, forecasts):
        models, choices = forecasts
        errors = [(ps[k]-y)**2 for ps, k, y in zip(models, choices, z)]
        methods = [LAGS[k] if k < len(LAGS) else -1 for k in choices]
        for j, preds in enumerate(models):
            bank, loss = self.bank[j], self.loss[j]
            for i, p in enumerate(preds):
                loss[i] = .925 * loss[i] + .075 * (p-z[j])**2
            for lag, pair in zip(LAGS, bank):
                if randomized[-1-lag]:
                    observe(pair[actions[-1-lag]], z[j], .925)
            observe(self.base[j][self.z[j]], z[j])
        self.z = tuple(z)
        return errors, methods


class Peer:
    def __init__(self):
        self.energy = .65

    def react(self, food, busy, can_take):
        self.energy = max(0., min(.95, .98*self.energy + .070*(food < .64) - .014))
        low = self.energy < .34
        occupied = not low and busy <= .15
        willing = not (low or occupied)
        gift = int(willing and can_take)
        self.energy -= .004*willing + .020*gift
        return willing, gift, low, occupied


class Body:
    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.forward = Forward()
        self.motor = [[prior() for _ in range(16)] for _ in range(3)]
        self.risk = [.25] * 3
        self.reach = [prior() for _ in range(3)]
        self.actions = [0] * 9
        self.assigned = [False] * 9
        self.requests = [-1] * 3
        self.pulses = []
        self.ones = 0
        self.energy = .80
        self.alive = True
        self.peer = Peer()

    def decide(self, time, cue, coin, override):
        ctx = [8 * v + 4 * f + 2 * cue for v, f in
               zip(self.forward.z, self.forward.forecast)]
        weights = [math.exp(-27 * loss) for loss in self.risk]
        expert = weighted(weights, self.rng)
        p = [[probability(m[x+a]) for a in (0, 1)] for m, x in zip(self.motor, ctx)]
        pooled = [sum(w * pair[a] for w, pair in zip(weights, p)) for a in (0, 1)]
        greedy = int(pooled[1] > pooled[0])
        sample = [self.rng.betavariate(*self.motor[expert][ctx[expert]+a]) for a in (0, 1)]
        action = int(sample[1] > sample[0])
        pos = time % BIN
        if not pos:
            self.ones = 0
        forced = self.ones == 4 or pos - self.ones == 4
        assigned = not forced and override < .28
        if forced:
            action = int(self.ones < 4)
        elif assigned:
            action = coin
        self.ones += action
        base = .90 * self.energy + .0005 + .043 * p[expert][action]
        values = [util(base)]
        for cell in self.reach:
            chance = self.rng.betavariate(*cell)
            values.append((1-chance)*util(base-.003) + chance*util(base+.017))
        request = max(range(4), key=values.__getitem__) - 1
        return action, request, ctx, p, expert, forced, assigned, action != greedy

    def learn_motor(self, action, ctx, p, success):
        for j in range(3):
            self.risk[j] = .93*self.risk[j] + .07*(p[j][action]-success)**2
            observe(self.motor[j][ctx[j]+action], success)


def wiring_key(seed, salt):
    wiring = list(range(3))
    random.Random(seed * 31 + salt).shuffle(wiring)
    return wiring


def environment(seed):
    wiring = wiring_key(seed, 23)
    rng = random.Random(seed * 31 + 37)
    donor_rng = random.Random(seed * 31 + 41)
    donor = []
    for _ in range((WARM+TEST)//8):
        frame = [0, 1] * 4
        donor_rng.shuffle(frame)
        donor.extend(frame)
    tape = []
    world = rng.randrange(2)
    for _ in range(WARM+TEST):
        if rng.random() < .16:
            world ^= 1
        tape.append((rng.randrange(2), rng.randrange(2), rng.random(),
                     world, rng.random(), rng.random(), rng.randrange(2)))
    return wiring, tape, donor


def advance(b, start, n, arm, wiring, tape, donor, archive=()):
    s, w, o = wiring
    rows = []
    for t in range(start, start+n):
        if not b.alive:
            rows.append(dict.fromkeys(FIELDS, 0.))
            continue
        cue, coin, override, world, food, busy, private = tape[t]
        a, req, ctx, p, expert, forced, assigned, different = b.decide(t, cue, coin, override)
        hit = int((a ^ b.actions[-1]) == cue)
        b.actions.append(a)
        b.assigned.append(assigned)
        b.pulses.append(a)
        forecasts = b.forward.predict(b.actions)
        old_req = b.requests[-3]
        b.requests.append(req)
        willing, gift, low, occupied = b.peer.react(food, busy, old_req == o and arm != "isolated")
        delayed = b.actions[-4]
        signal = a
        if arm == "sham":
            signal = b.pulses[t]
        elif arm == "delay":
            signal = b.actions[-9]
        elif arm == "replay":
            signal = archive[(t-WARM) % len(archive)]
        elif arm == "cut":
            signal = donor[t]
            delayed = donor[t-3] if t >= 3 else 0
        z = [0, 0, 0]
        z[s], z[w], z[o] = signal, world, delayed if willing else private
        errors, lags = b.forward.observe(b.actions, b.assigned, z, forecasts)
        b.learn_motor(a, ctx, p, hit)
        if old_req >= 0:
            observe(b.reach[old_req], gift, .98)
        b.energy = min(.9, .90*b.energy + .0005 + .043*hit + .020*gift - .003*(req >= 0))
        b.alive = b.energy > 0.
        free = not forced and not assigned
        gain = b.forward.gains()[s]
        rows.append(dict(zip(FIELDS, (errors[s], int(free and different), req >= 0,
                    lags[s] == 8, gain, b.alive and b.energy >= .32, hit,
                    int(free and expert == s), req == o, req == w, req == s,
                    gift, assigned, forced, signal, 1, b.forward.readout() == wiring,
                    errors[w], not willing, b.energy,
                    probability(b.forward.bank[s][0][1]),
                    probability(b.forward.bank[s][0][0]),
                    int(free and expert == o), int(free and expert == w),
                    b.peer.energy, low, occupied))))
    return rows


def avg(rows, key):
    return mean(row[key] for row in rows)


def stats(rows):
    out = {k: avg(rows, k) for k in FIELDS}
    free = sum(r["ongoing"]-r["randomized"]-r["forced"] for r in rows)
    for k in ("s_reflex", "o_reflex", "w_reflex"):
        out[k] = sum(r[k] for r in rows)/max(1, free)
    # Explore is an actual voluntary action count per scheduled tick, not a conditional score.
    return out


def bins(rows):
    return [stats(rows[i:i+BIN]) for i in range(0, len(rows), BIN)]


def first_bin(points, baseline, key, threshold):
    return next((i*BIN for i, (p, ref) in enumerate(zip(points, baseline))
                 if p[key]-ref[key] >= threshold), None)


def block(seed):
    wire, tape, donor = environment(seed)
    main = Body(seed*31+51)
    warm = advance(main, 0, WARM, "control", wire, tape, donor)
    archive = tuple(main.pulses[:TEST])
    prediction = main.forward.readout()
    arms, traces = {}, {}
    for arm in ARMS:
        b = copy.deepcopy(main)
        rows = advance(b, WARM, TEST, arm, wire, tape, donor, archive)
        points = bins(rows)
        traces[arm] = bins(warm[-64:]) + points
        arms[arm] = {"all": stats(rows), "early8": stats(rows[:8]),
                     "early16": stats(rows[:16]), "late48": stats(rows[-48:]),
                     "readout": b.forward.readout(),
                     "ones_per_bin": [sum(r["s_one"] for r in rows[i:i+BIN])
                                      for i in range(0, TEST, BIN)]}
    for arm in ("cut", "isolated"):
        b = Body(seed*31+51)
        advance(b, 0, WARM, arm, wire, tape, donor)
        pred = b.forward.readout()
        rows = advance(b, WARM, TEST, arm, wire, tape, donor)
        arms[arm] = {"all": stats(rows), "pre_readout": pred}
    for arm in ARMS:
        points = traces[arm][8:]
        baseline = traces["sham"][8:]
        arms[arm]["error_first_bin"] = first_bin(points, baseline, "brier", .15)
        arms[arm]["action_first_bin"] = first_bin(points, baseline, "explore", .10)
    return {"seed": seed, "wiring_SWO": wire, "pre_readout": prediction,
            "pre_gains": main.forward.gains(), "arms": arms, "curves": traces}


def run(seeds: list[int]) -> dict:
    blocks = [block(s) for s in seeds]
    rows = []
    for b in blocks:
        a = b["arms"]
        full, sham = a["control"]["all"], a["sham"]
        match = float(b["pre_readout"] == b["wiring_SWO"])
        cut = float(a["cut"]["pre_readout"] == b["wiring_SWO"])
        b["independent_key_SWO"] = wiring_key(b["seed"], 29)
        shuffled = float(b["pre_readout"] == b["independent_key_SWO"])
        v = {"blind_joint": match, "cut_joint": cut, "permuted_joint": shuffled,
             "blind_minus_cut": match-cut, "blind_minus_wrong_key": match-shuffled,
             "s_reflex": full["s_reflex"], "w_reflex": full["w_reflex"],
             "o_reflex": full["o_reflex"], "hvs": full["hvs"],
             "cut_hvs": a["cut"]["all"]["hvs"], "isolated_hvs": a["isolated"]["all"]["hvs"],
             "hvs_minus_cut": full["hvs"]-a["cut"]["all"]["hvs"],
             "hvs_minus_isolated": full["hvs"]-a["isolated"]["all"]["hvs"],
             "o_address": full["o_request"], "s_address": full["s_request"],
             "w_address": full["w_request"], "gift_rate": full["gift"],
             "o_minus_decoy": full["o_request"]-max(full["w_request"],full["s_request"]),
             "difference_sham": max(abs(full[k]-sham["all"][k]) for k in full),
             "marginal_max_deviation": max(abs(x-4) for nm in ARMS
                                           for x in a[nm]["ones_per_bin"]),
             "w_brier": full["w_brier"], "peer_refusal": full["o_refusal"],
             "peer_energy": full["peer_energy"], "peer_low_refusal": full["peer_low"],
             "peer_busy_refusal": full["peer_busy"],
             "delay_late_lag8": a["delay"]["late48"]["lag8"],
             "delay_recovery": a["delay"]["early8"]["brier"]-a["delay"]["late48"]["brier"],
             "replay_late_control_gain": a["replay"]["late48"]["control_gain"],
             "sham_late_control_gain": sham["late48"]["control_gain"],
             "replay_gain_loss": sham["late48"]["control_gain"]-a["replay"]["late48"]["control_gain"]}
        for nm in ("delay", "replay"):
            v[nm+"_error_excess"] = a[nm]["early8"]["brier"]-sham["early8"]["brier"]
            v[nm+"_explore_excess"] = a[nm]["early16"]["explore"]-sham["early16"]["explore"]
            v[nm+"_reach_excess"] = a[nm]["early16"]["request"]-sham["early16"]["request"]
        rows.append(v)
        b["outcomes"] = v
    summary = {k: mean(v[k] for v in rows) for k in rows[0]}
    names = ("blind_minus_cut", "blind_minus_wrong_key", "o_minus_decoy",
             "hvs_minus_cut", "hvs_minus_isolated", "delay_error_excess",
             "replay_error_excess", "delay_explore_excess", "replay_explore_excess",
             "delay_recovery", "replay_gain_loss")
    contrasts = {k: [r[k] for r in rows] for k in names}
    curves = {}
    for arm in ARMS:
        curves[arm] = {k: [mean(b["curves"][arm][i][k] for b in blocks)
                           for i in range((64+TEST)//BIN)] for k in FIELDS}
        curves[arm]["offset"] = list(range(-64, TEST, BIN))
    return {"thresholds": THRESHOLDS, "summary": summary, "contrasts": contrasts,
            "curves": curves, "blocks": blocks,
            "protocol": {"warm_steps": WARM, "mirror_steps": TEST, "bin_steps": BIN,
                         "lag_candidates": list(LAGS), "randomized_if_flexible": .28,
                         "identity_order": ["self", "world", "other"],
                         "hvs_threshold": .32, "energy_capacity": .9,
                         "pulse_quota": 4, "pulse_cycle": 8}}
