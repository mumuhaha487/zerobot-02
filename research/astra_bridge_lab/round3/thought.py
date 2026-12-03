"""Two-window reward-trained full-vocabulary token relay and matched query controls."""

from runtime_r3 import RESULTS, load_model, save_json

import hashlib
import json
import math
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


TRAIN_NAMES = "Alder Birch Cedar Elm Hazel Maple Pine Reed Slate Flint Willow Birchwood".split()
TEST_NAMES = ("Afton Baxter Calder Dover Eider Fallow Garnet Haven Indigo Jasper Kelso Linden "
              "Marlow Norton Ormond Palmer Quartz Rowan Selby Truro Upton Vale Weston York").split()
DRINK = [["causes illness", "upsets the stomach", "makes people sick", "poisons the drinker"],
         ["restores energy", "quenches thirst", "revives the drinker", "helps people recover"]]
TOUCH = [["irritates bare skin", "burns the hands", "causes a rash", "hurts the skin"],
         ["soothes bare skin", "heals the hands", "relieves a rash", "helps the skin recover"]]
NEW_DRINK = [["brings on nausea", "leaves people retching", "induces stomach cramps"],
             ["provides nourishment", "rehydrates a traveler", "relieves exhaustion"]]
NEW_TOUCH = [["blisters the fingers", "inflames a wound", "leaves a painful welt"],
             ["calms inflammation", "eases an itch", "repairs damaged tissue"]]
TRAIN_STYLES = [("At {} spring, drinking the water {}.", " Bathing in it {}."),
                ("At {} well, swallowing the liquid {}.", " Applying it externally {}."),
                ("In {}, taking a sip {}.", " Washing with it {}.")]
TEST_STYLES = [("The field entry for {} says a mouthful {}.", " On contact, the same fluid {}."),
               ("Witnesses at {} say ingestion {}.", " Rubbing a drop on the arm {}."),
               ("Records from {} say a thirsty person's first sip {}.", " A splash on the wrist {}.")]
STEPS, BATCH, ARMS = 170, 24, ("token", "query_mass", "query_direct")
ANCHORS = (" red", " blue", " green", " gold")


def corpus():
    rows = []
    for train, names in [(True, TRAIN_NAMES), (False, TEST_NAMES)]:
        for block, name in enumerate(names):
            rng = np.random.default_rng((51000 if train else 83000) + block)
            for stratum in (["training-a", "training-b"] if train else ["familiar-phrases", "new-phrases"]):
                styles = TRAIN_STYLES if train else TEST_STYLES
                left, right = (NEW_DRINK, NEW_TOUCH) if stratum == "new-phrases" else (DRINK, TOUCH)
                a, b = styles[int(rng.integers(len(styles)))]
                pairs = [[rng.choice(x) for x in pool] for pool in (left, right)]
                for state in range(4):
                    x = a.format(name, pairs[0][state // 2])
                    y = b.format(pairs[1][state % 2])
                    rows.append(dict(split="train" if train else "test", block=block, stratum=stratum,
                                     entity=name, state=state, first=x, second=y))
    return rows


def token_inputs(tok, rows):
    # The two messages share one causal sequence. Their boundary is part of the sensor format.
    out = []
    for r in rows:
        a = tok.encode(r["first"], add_special_tokens=False)
        b = tok.encode(r["second"], add_special_tokens=False)
        out.append((a + b, len(a) - 1))
    return out


@torch.no_grad()
def extract(lm, items):
    lens = torch.tensor([len(x) for x, _ in items])
    ids = nn.utils.rnn.pad_sequence([torch.tensor(x) for x, _ in items], batch_first=True)
    mask = torch.arange(ids.shape[1])[None, :] < lens[:, None]
    h = lm.model(input_ids=ids, attention_mask=mask.long(), use_cache=False).last_hidden_state
    ix = torch.arange(len(items))
    last = h[ix, lens - 1]
    return torch.cat([h[ix, [j for _, j in items]], last], dim=1), last


def relay(packet):
    # Current only at tick zero. Recurrent spikes maintain the trace through three silent ticks.
    v = torch.zeros_like(packet)
    spike = torch.zeros_like(packet)
    for tick in range(4):
        v = .25 * v + 1.15 * spike + (1.35 * packet if tick == 0 else 0)
        discrete = (v >= 1).to(v.dtype)
        spike = discrete + (v - v.detach())
        v = v - spike
    return spike


class Interface(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.sender = nn.Linear(width, 4)
        nn.init.zeros_(self.sender.weight)
        nn.init.zeros_(self.sender.bias)
        # Four weak, balanced initial response profiles. Both arms start with the same receiver.
        self.receiver = nn.Parameter(torch.tensor([[-.45, .45], [.45, -.45], [-.45, -.45], [.45, .45]]))
        self.prior = nn.Parameter(torch.zeros(2))

    def chance(self, delayed_trace):
        return (delayed_trace @ self.receiver + self.prior).sigmoid()


def dictionary(lm, tok):
    w = lm.get_output_embeddings().weight.detach()
    pieces = [tok.encode(s, add_special_tokens=False) for s in ANCHORS]
    assert all(len(i) == 1 for i in pieces)
    ids = torch.tensor([i[0] for i in pieces])
    a = w[ids]
    # Dual basis: each coefficient adds one logit to its own anchor and zero to the other three.
    basis = torch.linalg.solve(a @ a.T, a)
    channel = torch.arange(len(w)) % 4
    channel[ids] = torch.arange(4)
    return ids, basis, basis @ w.T, F.one_hot(channel, 4).float(), channel


def scores(model, arm, inputs, native, proj, hot, carrier):
    delta = model.sender(inputs)
    if arm == "query_direct":
        return delta
    logits = native + (delta + carrier) @ proj
    if arm == "query_mass":
        # Continuous full-vocabulary pooling; the writer chooses only among four physical channels.
        return (logits.softmax(-1) @ hot).clamp_min(1e-30).log()
    return logits


def hard_sample(logits, g):
    noise = -torch.empty_like(logits).exponential_(generator=g).log()
    soft = ((logits + noise) / 1.25).softmax(-1)
    selected = soft.argmax(-1)
    return selected, soft


def logged_payoffs(rows):
    # Collect both actions under a uniform exploration policy for both delayed contexts.
    # The learner sees the executed action and its immediate consequence, not a source-state label.
    pay = torch.empty(len(rows), 2, 2)
    for i, r in enumerate(rows):
        for q in range(2):
            beneficial = (r["state"] // 2, r["state"] % 2)[q]
            for act in range(2):
                pay[i, q, act] = 1 if act == beneficial else -1
    return pay


def fit(arm, x, native, proj, hot, channel, carrier, pay):
    model = Interface(x.shape[1])
    optimizer = torch.optim.Adam([
        dict(params=model.sender.parameters(), lr=.0018),
        dict(params=[model.receiver, model.prior], lr=.035)])
    sample_rng = torch.Generator().manual_seed(3121)
    token_rng = torch.Generator().manual_seed(9949)
    history = []
    for step in range(STEPS):
        idx = torch.randint(len(x), (BATCH,), generator=sample_rng)
        logits = scores(model, arm, x[idx], native[idx], proj, hot, carrier)
        selected, soft = hard_sample(logits, token_rng)
        # The actual forward trace must be a function of the sampled ID alone.
        # The straight-through path estimates gradients through categorical choices.
        hard = F.one_hot(channel[selected] if arm == "token" else selected, 4).float()
        soft_packet = soft @ hot if arm == "token" else soft
        trace = relay(hard + (soft_packet - soft_packet.detach()))
        chance = model.chance(trace)
        rewards = pay[idx]
        expected = ((1 - chance) * rewards[:, :, 0] + chance * rewards[:, :, 1]).mean()
        loss = -expected + .08 * model.sender.weight.square().sum() / 4
        optimizer.zero_grad()
        loss.backward()
        if step in (0, STEPS // 2, STEPS - 1):
            history.append(dict(step=step, reward=float(expected.detach()),
                                sender_grad=float(model.sender.weight.grad.norm())))
        optimizer.step()
    return model, history


def mi(x, y):
    x = np.asarray(x)
    y = np.asarray(y)
    _, a = np.unique(x, return_inverse=True)
    _, b = np.unique(y, return_inverse=True)
    bins = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(bins, (a, b), 1)
    joint = bins / bins.sum()
    independent = joint.sum(1)[:, None] * joint.sum(0)[None, :]
    mask = joint > 0
    return float((joint[mask] * np.log2(joint[mask] / independent[mask])).sum())


def information(ids, packets, rows):
    state = np.array([r["state"] for r in rows])
    groups = state.reshape(-1, 4)
    rng = np.random.default_rng(91273)
    null = []
    for _ in range(511):
        perm = np.take_along_axis(groups, rng.random(groups.shape).argsort(1), axis=1).ravel()
        null.append([mi(ids, perm), mi(packets, perm)])
    obs = np.array([mi(ids, state), mi(packets, state)])
    vals = np.array(null)
    return dict(raw_id_unique=len(set(map(int, ids))), channels_used=len(set(map(int, packets))),
                raw_id_state_mi_bits=obs[0], channel_state_mi_bits=obs[1],
                raw_id_null_mean=vals[:, 0].mean(), channel_null_mean=vals[:, 1].mean(),
                permutation_p_raw=float((1 + (vals[:, 0] >= obs[0] - 1e-10).sum()) / 512),
                permutation_p_channel=float((1 + (vals[:, 1] >= obs[1] - 1e-10).sum()) / 512))


@torch.no_grad()
def decision(model, packets):
    # Target window has only the relay spikes and its newly revealed modality bit.
    return (model.chance(relay(packets)) >= .5).long().numpy()


def evaluate(acts, rows, episodes=32, windows=12):
    stats = []
    for b in range(len(TEST_NAMES)):
        rng = np.random.default_rng(72300 + b)
        ix = np.array([i for i, r in enumerate(rows) if r["block"] == b])
        truth = np.array([(rows[i]["state"] // 2, rows[i]["state"] % 2) for i in ix])
        correct = acts[ix] == truth
        res = dict(block=b, accuracy=float(correct.mean()), familiar_accuracy=float(correct[:4].mean()),
                   new_phrase_accuracy=float(correct[4:].mean()))
        chosen = rng.integers(len(ix), size=(episodes, windows))
        query = rng.integers(2, size=chosen.shape)
        shock = rng.choice(3, size=chosen.shape, p=[.71, .19, .10])
        ok = correct[chosen, query]
        e = np.full(episodes, 3)
        good = 0
        for i in range(windows):
            e = np.where(e == 0, 0, (e + np.where(ok[:, i], 1, -1) - shock[:, i]).clip(0, 5))
            good += int((e >= 2).sum())
        res.update(hvs=good / (episodes * windows), deaths=int((e == 0).sum()))
        stats.append(res)
    return dict(accuracy=float(np.mean([v["accuracy"] for v in stats])),
                hvs=float(np.mean([v["hvs"] for v in stats])),
                familiar_accuracy=float(np.mean([v["familiar_accuracy"] for v in stats])),
                new_phrase_accuracy=float(np.mean([v["new_phrase_accuracy"] for v in stats])),
                deaths=sum(v["deaths"] for v in stats), blocks=stats)


def contrast(a, b):
    x = np.array([u["hvs"] - v["hvs"] for u, v in zip(a["blocks"], b["blocks"])])
    rng = np.random.default_rng(12601)
    lo, hi = np.percentile(x[rng.integers(len(x), size=(20000, len(x)))].mean(1), [2.5, 97.5])
    return dict(delta=float(x.mean()), ci95=[float(lo), float(hi)], blocks_ge_005=int((x >= .05).sum()),
                passes_point_threshold=bool(x.mean() >= .05), passes_lower_bound=bool(lo >= .05),
                block_deltas=x.tolist())


@torch.no_grad()
def stopwatch(lm, items, models, mean, std, basis, hot, channel, carrier, references):
    rng = np.random.default_rng(81205)
    def run(i, arm):
        start = time.perf_counter()
        x, end = extract(lm, [items[i]])
        adapter = models[arm]
        delta = adapter.sender((x - mean) / std)
        if arm == "query_direct":
            packet = int(delta.argmax())
        else:
            logits = lm.lm_head(end + (delta + carrier) @ basis)
            if arm == "token":
                code = int(logits.argmax())
                assert code == int(references[arm][i])
                packet = int(channel[code])
            else:
                packet = int((logits.softmax(-1) @ hot).argmax())
        assert packet == int(channel[references[arm][i]] if arm == "token" else references[arm][i])
        decision(adapter, F.one_hot(torch.tensor([packet]), 4).float())
        return (time.perf_counter() - start) * 1000
    for arm in ARMS:
        run(0, arm)
    picks = rng.choice(len(items), size=12, replace=False).tolist()
    raw = {arm: [] for arm in ARMS}
    for i in picks:
        for arm in rng.permutation(ARMS):
            raw[arm].append(run(i, arm))
    budget = math.ceil(max(np.max(vals) for vals in raw.values()) * 1.20)
    padded = {arm: [] for arm in ARMS}
    for i in picks:
        for arm in rng.permutation(ARMS):
            start = time.perf_counter()
            run(i, arm)
            remaining = budget / 1000 - (time.perf_counter() - start)
            if remaining > 0:
                time.sleep(remaining)
            padded[arm].append((time.perf_counter() - start) * 1000)
    return dict(raw_ms=raw, equal_wall_ms=padded, target_ms=budget, test_indices=picks,
                raw_median_ms={k:float(np.median(v)) for k,v in raw.items()},
                padded_median_ms={k:float(np.median(v)) for k,v in padded.items()})


def main():
    lm, tok = load_model()
    rows = corpus()
    n = sum(r["split"] == "train" for r in rows)
    tr, te = rows[:n], rows[n:]
    assert {r["entity"] for r in tr}.isdisjoint(r["entity"] for r in te)
    assert {r["first"] + r["second"] for r in tr}.isdisjoint(r["first"] + r["second"] for r in te)
    items = token_inputs(tok, rows)
    xx, ends = zip(*(extract(lm, items[i:i + 8]) for i in range(0, len(items), 8)))
    xx, ends = torch.cat(xx), torch.cat(ends)
    native = lm.lm_head(ends).detach()
    mean, std = xx[:n].mean(0), xx[:n].std(0).clamp_min(.15)
    x = (xx - mean) / std
    ids, basis, proj, hot, channel = dictionary(lm, tok)
    # Calibration uses only training sources: equalize each anchor's mean starting logit at
    # the mean unmodified top logit. All vocabulary rows remain eligible during learning and use.
    carrier = native[:n].amax(1).mean() - native[:n, ids].mean(0)
    pay = logged_payoffs(tr)
    models, learning, before = {}, {}, {}
    initial = Interface(x.shape[1])
    for arm in ARMS:
        with torch.no_grad():
            before[arm] = scores(initial, arm, x, native, proj, hot, carrier).argmax(-1)
        models[arm], learning[arm] = fit(arm, x[:n], native[:n], proj, hot, channel, carrier, pay)
    all_selected = {"native":native.argmax(-1), **{"before_" + a: v for a,v in before.items()}}
    with torch.no_grad():
        for arm in ARMS:
            all_selected[arm] = scores(models[arm], arm, x, native, proj, hot, carrier).argmax(-1)
    test_selected = {k:v[n:] for k,v in all_selected.items()}
    token_arms = ("native", "before_token", "token")
    packets = {k:(channel[v] if k in token_arms else v) for k,v in test_selected.items()}
    summary = {}
    for arm, codes in packets.items():
        policy = models[arm] if arm in ARMS else initial
        summary[arm] = evaluate(decision(policy,F.one_hot(codes,4).float()), te)
    group = np.arange(len(te)).reshape(-1,4)
    rand = np.random.default_rng(85321)
    shuffle = np.take_along_axis(group,rand.random(group.shape).argsort(1),axis=1).ravel()
    for name, tokens in [("token_swap", test_selected["token"][shuffle]),
                         ("token_opposite",test_selected["token"][group[:, ::-1].copy().ravel()]),
                         ("native_trained_reader",test_selected["native"])]:
        summary[name] = evaluate(decision(models["token"], F.one_hot(channel[tokens],4).float()), te)
    summary["token_zero"] = evaluate(decision(models["token"], torch.zeros(len(te),4)), te)
    metrics = {}
    logs = []
    for label in ("native","before_token","token"):
        metrics[label] = information(test_selected[label].numpy(), packets[label].numpy(), te)
        metrics[label]["fraction_anchor_ids"] = float(torch.isin(test_selected[label],ids).float().mean())
    train_act = decision(models["token"], F.one_hot(channel[all_selected["token"][:n]],4).float())
    truth_train = np.array([(r["state"]//2,r["state"]%2) for r in tr])
    for i,r in enumerate(rows):
        entry = {**r, "ids":{}, "packet":{}}
        for arm, selected in all_selected.items():
            code = int(selected[i])
            if arm in token_arms:
                entry["ids"][arm] = code
            entry["packet"][arm] = int(channel[code]) if arm in token_arms else code
        logs.append(entry)
    with (RESULTS / "thought_sources.jsonl").open("w",encoding="utf8") as f:
        for record in logs:
            f.write(json.dumps(record,ensure_ascii=False) + "\n")
    result = dict(method="unmasked full-vocabulary straight-through Gumbel; hash-to-four spiking relay",
                  vocab=len(hot), anchor_tokens=dict(zip(ANCHORS,ids.tolist())), carrier=carrier.tolist(),
                  train_sources=n, test_sources=len(te), unique_train_sources=len(set(r["first"]+r["second"] for r in tr)),
                  unique_test_sources=len(set(r["first"]+r["second"] for r in te)),
                  train_logged_interactions=n*4, heldout_worlds=len(TEST_NAMES), train_updates=STEPS,
                  batch_size=BATCH, gradient_samples_per_arm=STEPS*BATCH,
                  trainable_per_arm=sum(p.numel() for p in initial.parameters()), packet_bits=2,
                  train_token_accuracy=float((train_act == truth_train).mean()),
                  test_trajectories_per_block=32, targets_per_trajectory=12,
                  learning=learning, information=metrics, summary=summary,
                  paired={"token_minus_" + a:contrast(summary["token"],summary[a]) for a in
                          ("query_mass","query_direct","token_swap","token_zero","token_opposite","before_token")},
                  token_counts_by_state={label:{str(s):dict(Counter(str(int(test_selected[label][i])) for i,r in enumerate(te)
                                                                   if r["state"]==s)) for s in range(4)} for label in token_arms},
                  observed_token_text={str(i):tok.decode([i]) for i in set(int(v) for arm in token_arms
                                                                          for v in test_selected[arm])},
                  sources_sha256=hashlib.sha256((RESULTS/"thought_sources.jsonl").read_bytes()).hexdigest())
    save_json("thought.json", result)
    timings = stopwatch(lm, items[n:], models, mean, std, basis, hot, channel, carrier, test_selected)
    save_json("thought_timing.json", timings)
    print("B2:", {a:(round(summary[a]["accuracy"],4),round(summary[a]["hvs"],4)) for a in ARMS}, flush=True)


if __name__ == "__main__":
    main()
