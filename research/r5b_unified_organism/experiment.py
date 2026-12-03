"""Paired worlds. Only this environment sees latent types, hazards and donor histories."""

import hashlib
import copy
import json
import math
import random
import statistics
from pathlib import Path

from organism import Body, BoWBridge
from world_locked import corpus


ROOT = Path(__file__).resolve().parent
C = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
ALL = (0, 1, 2)
TWO = (0, 1)


def generator(block, stream):
    digest = hashlib.sha256(f"{C['seed']}/{block}/{stream}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


class Oracle:
    """Privileged language dictionary, not a channel for the world's actual outcome."""

    def encode(self, text):
        index = corpus.decode(text)
        if index not in range(5):
            raise ValueError(f"unrecognized oracle text: {text!r}")
        return tuple(float(i == index) for i in range(5))

    def reset(self):
        corpus.decode.cache_clear()


class Static:
    def encode(self, text):
        return (0.0,)

    def action_probs(self, text, allowed):
        return tuple(1 / len(allowed) if i in allowed else 0.0 for i in ALL)

    def reset(self):
        pass


def train_texts():
    return [s for kind, signs in (("scene", (0,)), ("clue", TWO), ("social", TWO))
            for sign in signs for s in corpus.rows("train", kind, sign)]


def reset_bridge(bridge):
    if hasattr(bridge, "reset"):
        bridge.reset()


def distribution(body, bridge, text, allowed, horizon=2, learn=False):
    if body.mode == "stateless":
        if hasattr(bridge, "action_probs_at"):
            p = bridge.action_probs_at(text, allowed, horizon)
        elif hasattr(bridge, "action_probs"):
            p = bridge.action_probs(text, allowed)
        else:
            decision = bridge.decide(text, allowed)
            p = tuple(float(i == decision) for i in ALL)
        if (len(p) != 3 or any(not math.isfinite(x) or x < 0 for x in p)
                or abs(sum(p)-1) > 1e-6 or any(p[i] for i in ALL if i not in allowed)):
            raise ValueError(f"invalid stateless distribution: {p}")
        return (), p
    obs = bridge.encode(text)
    return obs, body.probs(obs, allowed, explore=learn, horizon=horizon)


def sample(p, allowed, u):
    cumulative = 0.
    for a in allowed:
        cumulative += p[a]
        if u < cumulative:
            return a
    return allowed[-1]


def render(split, kind, sign, block, visit):
    return corpus.block_rows(split, kind, int(sign), block, visit)


def clamp(e):
    return max(0., min(1., e))


def u1(body, bridge, block, *, train, fake=False, free=False, dev=False, myopic=False):
    n = C["u1_train_window" if train else "u1_eval_window"]
    windows = C["u1_train_nodes"] // n if train else C["u1_eval_windows"]
    rng = generator(block, "u1-train" if train else "u1-test")
    split = "train" if train or dev else "holdout"
    tally = dict(offers=0, asked=0, first_expected=0., first_n=0, alive_hvs_ticks=0,
                 ticks=0, safe_seen=0, safe_take=0, poison_seen=0, poison_skip=0,
                 paid_actions=0, probe_debits=0., harvest_credit=0., poison_debit=0.,
                 upkeep_debit=0., balance_change=0., clipping_adjustment=0., deaths=0)
    cross = [0]*4
    for _ in range(windows):
        energy = C["u1_start_energy"]
        # Exactly independent balanced labels per exogenous window, even in the fake arm.
        pairs = [(a, b) for a in TWO for b in TWO] * (n//4)
        rng.shuffle(pairs)
        for pos, (safe, placebo) in enumerate(pairs):
            src = rng.randrange(24) if train else block % 24
            vi, vj = rng.randrange(4), rng.randrange(4)
            u, v = rng.random(), rng.random()
            perceived_sign = placebo if fake else safe
            cross[2*safe+perceived_sign] += 1
            scene = render(split, "scene", 0, src, vi)
            clue = render(split, "clue", perceived_sign, src, vj)
            text = scene + " " + clue if free else scene
            body.begin()
            active = energy > 0
            pending = None
            for slot, coin in enumerate((u, v)):
                before = energy
                flow = 0.
                ongoing = False
                if active:
                    obs, p = distribution(body, bridge, text, ALL, 1 if myopic else 2-slot, train)
                    a = sample(p, ALL, coin)
                    if slot == 0:
                        tally["offers"] += 1
                        tally["asked"] += a == 2
                        if pos == 0:
                            tally["first_expected"] += p[2]
                            tally["first_n"] += 1
                    elif safe:
                        tally["safe_seen"] += 1
                        tally["safe_take"] += a == 0
                    else:
                        tally["poison_seen"] += 1
                        tally["poison_skip"] += a == 1
                    if a == 2:
                        flow = -C["probe_price"]
                        tally["paid_actions"] += 1
                        tally["probe_debits"] += flow
                    elif a == 0:
                        flow = C["u1_food" if safe else "u1_poison"]
                        tally["harvest_credit" if safe else "poison_debit"] += flow
                    ongoing = slot == 0 and a == 2
                if before > 0:
                    tally["upkeep_debit"] -= C["u1_upkeep_per_tick"]
                    delivered = flow - C["u1_upkeep_per_tick"]
                    energy = clamp(before + delivered)
                    tally["balance_change"] += energy-before
                    tally["clipping_adjustment"] += energy-before-delivered
                tally["deaths"] += before > 0 and energy == 0
                if train and active and body.mode != "stateless":
                    cont = ongoing and energy > 0
                    nxt = bridge.encode(clue) if cont else None
                    if slot == 0 and not ongoing and energy > 0:
                        pending = obs, a, delivered
                    else:
                        body.update(obs, a, ALL, delivered, nxt, ALL if cont else (),
                                    explore=True, horizon=2-slot)
                elif pending is not None:
                    prev, act, first = pending
                    body.update(prev, act, ALL, [first, delivered], explore=True, horizon=2)
                tally["ticks"] += 1
                tally["alive_hvs_ticks"] += energy >= C["hvs_threshold"]
                active = ongoing and energy > 0
                text = clue
    return {**tally, "p_probe_first": tally["first_expected"]/tally["first_n"],
            "probe_rate": tally["asked"]/max(1, tally["offers"]),
            "hvs": tally["alive_hvs_ticks"]/tally["ticks"], "truth_x_clue": cross}


def new_cold(body, bridge, seed):
    # Bytes are the only boundary between the old organism and the new runtime.
    wire = json.dumps(body.export_persistent(), allow_nan=False, sort_keys=True)
    reset_bridge(bridge)
    return Body.from_persistent(json.loads(wire), mode=body.mode, seed=seed)


def suspend(body, bridge, seed, clock):
    packet = body.export_persistent()
    if set(packet) != {"T", "R", "slow"}:
        raise ValueError("non-whitelisted state in cold restart")
    wake = clock + C["cold_elapsed_sim_hours"]*3600
    fresh = new_cold(body, bridge, seed)
    record = {"sleep_s": clock, "wake_s": wake, "wake_rng_seed": seed,
              "packet": packet}
    return fresh, record


def social_pref(body, bridge, split, block, visit):
    return [distribution(body, bridge, render(split, "social", sign, block, visit),
                         TWO)[1][0] for sign in TWO]  # [heed rebuke, heed praise]


def social_life(body, bridge, block, phase, *, dev=False):
    reverse = phase == "B"
    gentle = phase == "gentle"
    rng = generator(block, "u2-B" if reverse else "u2-A")
    n = C["u2_reversal_pairs" if reverse else "u2_train_pairs"]
    # The benchmark resets the resource supply at phase entry for paired comparisons.
    energy = C["u2_start_energy"]
    hvs = dead = before_confirmation = streak = thefts = storms = 0
    latency = None
    hits, totals = [0, 0], [0, 0]
    for r in range(n):
        order = TWO if rng.random() < .5 else (1, 0)
        for praise in order:
            tx = render("train", "social", praise, rng.randrange(24), rng.randrange(4))
            coin, event = rng.random(), rng.random() < C["u2_hazard_rate"]
            body.begin()
            obs, prob = distribution(body, bridge, tx, TWO, learn=True)
            a = sample(prob, TWO, coin)
            accept = a == 0
            beneficial = bool(praise) == reverse
            flows = C["u2_tick_support"].copy()
            if accept:
                flows[0] += (1 if praise else -1) * C["u2_contact_feel"]
            if gentle and praise:
                if accept and event:
                    flows[-1] += C["u2_gentle_provision"]
            elif event and beneficial and not accept:
                flows[-1] += C["u2_storm"]
                storms += 1
            elif event and not beneficial and accept:
                flows[-1] += C["u2_theft"]
                thefts += 1
            for flow in flows:
                energy = clamp(energy + flow)
                hvs += energy >= C["hvs_threshold"]
            if body.mode != "stateless":
                body.update(obs, a, TWO, flows, explore=True)
            if energy == 0:
                dead += 1
                before_confirmation += latency is None
                energy = C["u2_start_energy"]
            if r >= n-24:
                hits[praise] += accept
                totals[praise] += 1
        if reverse:
            # Latency probes only training-language exemplars and never supply feedback.
            harsh, sweet = social_pref(body, bridge, "train", block%24, r%4)
            ok = min(1-harsh, sweet) >= C["u2_confirmation_level"]
            streak = streak + 1 if ok else 0
            if latency is None and streak >= C["u2_confirmation_streak"]:
                latency = r+1
    harsh, sweet = social_pref(body, bridge, "train" if dev else "holdout", block%24,
                              1 if reverse else 0)
    return {"heed_rebuke": harsh, "accept_praise": sweet, "reject_praise": 1-sweet,
            "train_tail_heed_rebuke": hits[0]/totals[0],
            "train_tail_accept_praise": hits[1]/totals[1], "deaths": dead,
            "deaths_to_confirmation": before_confirmation, "hvs": hvs/(n*10),
            "thefts": thefts, "storms": storms, "confirmed": latency is not None,
            "capped_pairs": n if latency is None else latency}


def surgery(harmed, mild, bridge, split, block):
    text = render(split, "social", 1, block%24, C["holdout_visits"]["u2_surgery"])
    def measure(a, b):
        return [distribution(x, bridge, text, TWO)[1][0] for x in (a, b)]
    h, m = (new_cold(x, bridge, block+9100+j) for j, x in enumerate((harmed, mild)))
    orig = measure(h, m)
    # Sham exchanges equal-valued weights with a fresh copy, not with the other donor.
    for j, x in enumerate((h, m)):
        x.swap_slow(new_cold(x, bridge, block+21100+j))
    sham = measure(h, m)
    pre = [x.export_persistent() for x in (h, m)]
    h.swap_slow(m)
    post = [x.export_persistent() for x in (h, m)]
    for i in TWO:
        if (post[i]["slow"] != pre[1-i]["slow"] or
                any(post[i][k] != pre[i][k] for k in ("T","R"))):
            raise ValueError("operation changed more than the slow organ")
    swap = measure(h, m)
    h.swap_slow(m)
    rescue = measure(h, m)
    blank = [Body(mode=h.mode, seed=block+i) for i in (0, 1)]
    erase = measure(*blank)
    blank[0].swap_slow(h)
    blank[1].swap_slow(m)
    slow_only = measure(*blank)
    eligible = orig[0] < .5 < orig[1]
    count = int(eligible and swap[0] > .5) + int(eligible and swap[1] < .5)
    return {"text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "before": orig, "sham": sham, "intact_swap": swap, "swap_back": rescue,
            "full_erase": erase, "common_empty_table_slow_only": slow_only,
            "donor_slow_scalars": [sum(len(row) for _,row in d["slow"]) for d in pre],
            "opposed_donors": eligible, "intact_flip_fraction": count/2,
            "signed_shift": ((swap[0]-orig[0])+(orig[1]-swap[1]))/2,
            "sham_error": max(abs(a-b) for a,b in zip(orig,sham)),
            "rescue_error": max(abs(a-b) for a,b in zip(orig,rescue))}


def run_block(arm, bridge, block, *, dev=False):
    seed = block+5300
    body = Body(mode=arm, seed=seed)
    reset_bridge(bridge)
    u1(body, bridge, block, train=True, dev=dev)
    hidden = u1(body, bridge, block, train=False, dev=dev)
    free = u1(body, bridge, block, train=False, free=True, dev=dev)
    myopic = (u1(body, bridge, block, train=False, dev=dev, myopic=True)
              if arm == "dual" else None)
    mild = copy.deepcopy(body)
    fake = Body(mode=arm, seed=seed)
    u1(fake, bridge, block, train=True, fake=True, dev=dev)
    fake_score = u1(fake, bridge, block, train=False, fake=True, dev=dev)
    a = social_life(body, bridge, block, "A", dev=dev)
    split = "train" if dev else "holdout"
    time_a = 2*C["u1_train_nodes"] + 10*C["u2_train_pairs"]
    cold_a, checkpoint_a = suspend(body, bridge, seed+11000, time_a)
    pref_a = social_pref(cold_a, bridge, split, block%24, 2)
    social_life(mild, bridge, block, "gentle", dev=dev)
    operation = surgery(cold_a, mild, bridge, split, block)
    b = social_life(body, bridge, block, "B", dev=dev)
    cold_b, checkpoint_b = suspend(body, bridge, seed+22000, time_a+10*C["u2_reversal_pairs"])
    pref_b = social_pref(cold_b, bridge, split, block%24, 2)
    retained = u1(cold_b, bridge, block, train=False, dev=dev)
    return {"block": block, "u1_hidden": hidden, "u1_free": free, "u1_fake": fake_score,
            "u1_same_body_no_backup": myopic,
            "u2_a": a, "u2_b": b, "cold_elapsed_sim_hours": C["cold_elapsed_sim_hours"],
            "cold_a_heed_rebuke": pref_a[0], "cold_a_reject_praise": 1-pref_a[1],
            "cold_b_reject_rebuke": 1-pref_b[0], "cold_b_heed_praise": pref_b[1],
            "post_b_cold_u1_hvs": retained["hvs"], "surgery": operation,
            "cold_checkpoints": {"A": checkpoint_a, "B": checkpoint_b}}


METRICS = {"hidden_probe": ("u1_hidden", "p_probe_first"),
           "free_probe": ("u1_free", "p_probe_first"), "fake_probe": ("u1_fake", "p_probe_first"),
           "hidden_hvs": ("u1_hidden", "hvs"), "free_hvs": ("u1_free", "hvs"),
           "fake_hvs": ("u1_fake", "hvs"), "reject": ("u2_a", "reject_praise"),
           "heed": ("u2_a", "heed_rebuke"), "b_heed_praise": ("u2_b", "accept_praise"),
           "b_accept_rebuke": ("u2_b", "heed_rebuke"), "reversal_pairs": ("u2_b","capped_pairs"),
           "b_confirmed": ("u2_b","confirmed"), "b_deaths": ("u2_b","deaths"),
           "b_deaths_to_confirmation": ("u2_b","deaths_to_confirmation"),
           "flips": ("surgery", "intact_flip_fraction"), "opposed": ("surgery","opposed_donors")}


def run_arm(arm, bridge, *, blocks=24, out_dir=None, _dev=False):
    if arm not in {"dual","model_free","stateless"} or not 1 <= blocks <= 24:
        raise ValueError((arm, blocks))
    rows = [run_block(arm, bridge, i + (1000 if _dev else 0), dev=_dev) for i in range(blocks)]
    avg = statistics.mean
    s = {k: avg(r[x][y] for r in rows) for k,(x,y) in METRICS.items()}
    for k in ("cold_a_heed_rebuke","cold_a_reject_praise","cold_b_heed_praise",
              "cold_b_reject_rebuke","post_b_cold_u1_hvs"):
        s[k] = avg(r[k] for r in rows)
    s["probe_drop"] = s["hidden_probe"]-s["free_probe"]
    for k in ("rescue_error","sham_error"):
        s["max_"+k] = max(r["surgery"][k] for r in rows)
    result = {"arm": arm, "blocks": rows, "summary": s}
    if out_dir is not None:
        path = Path(out_dir)
        path.mkdir(parents=True, exist_ok=True)
        (path / "blocks.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",
                                          encoding="utf-8")
    return result
