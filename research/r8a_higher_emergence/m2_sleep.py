"""Single-sweep offline consolidation in two physically separated waking sessions."""

import heapq
import random
from statistics import fmean


GAMMA = .92
WINDOW = 32
MAPS = 16
ARMS = ("sleep", "awake", "order_shuffle", "link_shuffle", "cold_restart",
        "sleep_search", "awake_search", "shuffle_four")


def backup(weights, edge, counts):
    s, a, u, delta, terminal = edge
    future = 0 if terminal else max(weights.get((u, j), 0.) for j in range(counts[u]))
    weights[s, a] = delta + GAMMA * future


def backwards(memory):
    # Raw outcome salience seeds a queue; the only links are matching observed IDs.
    incoming = {}
    queue = []
    for i, (s, a, u, r, done) in enumerate(memory):
        if not done:
            incoming.setdefault(u, []).append(i)
        heapq.heappush(queue, (-abs(r), i))
    seen = set()
    while queue:
        p, i = heapq.heappop(queue)
        if i in seen:
            continue
        seen.add(i)
        yield memory[i]
        for j in incoming.get(memory[i][0], ()):
            if j not in seen:
                heapq.heappush(queue, (GAMMA * p, j))


def make_map(rng):
    states = list(range(14))
    rng.shuffle(states)
    root, bridge, *rest = states
    dead, mid, end = rest[:3], rest[3:7], rest[7:11]
    root_dest = [bridge, *dead]
    rng.shuffle(root_dest)
    food = rng.randrange(4)
    trans = {}
    for a, u in enumerate(root_dest):
        trans[root, a] = (u, 0., False)
    for u in dead:
        trans[u, 0] = (root, -.12, True)
    for a, (m, e) in enumerate(zip(mid, end)):
        trans[bridge, a] = (m, -.012, False)
        trans[m, 0] = (e, -.012, False)
        trans[e, 0] = (root, .24 if a == food else -.14, True)
    counts = {s: 1 for s in states}
    counts.update({root: 4, bridge: 4})
    return root, bridge, root_dest.index(bridge), trans, counts


def awake_sessions(rng, root, bridge, trans, counts):
    memory, weights = [], {}
    for start, length in ((root, 1), (bridge, 3)):
        trials = list(range(4))
        rng.shuffle(trials)
        for first in trials:
            s, energy = start, .55
            for t in range(length):
                a = first if t == 0 else 0
                u, delta, terminal = trans[s, a]
                # Harvest/crash ends afternoon trials. Reset is outside memory.
                edge = (s, a, None if terminal else u, delta, terminal)
                assert start != root or (s == root and delta == 0 and not terminal)
                assert start != bridge or s != root
                energy += delta
                assert 0 < energy < 1
                memory.append(edge)
                backup(weights, edge, counts)
                if terminal:
                    break
                s = u
    assert len(memory) == len({(s, a) for s, a, *_ in memory}) == 16
    return weights, memory


def actions(scores, count):
    return max(range(count), key=scores)


def rollout(root, trans, counts, weights, model, start_energy):
    # The non-planning policy can only see the current state and its motor menu.
    def score(s, a, depth):
        if depth == 0 or (s, a) not in model:
            return weights.get((s, a), 0.)
        u, r, done = model[s, a]
        return r if done else r + GAMMA * max(score(u, j, depth-1) for j in range(counts[u]))

    path, viable, s, e = [], 0, root, start_energy
    for _ in range(WINDOW):
        a = actions(lambda j: score(s, j, 4 if model else 0), counts[s])
        u, r, _ = trans[s, a]
        e = max(0., min(1., e + r))
        path.append((s, a, e))
        viable += e >= .32
        if e <= 0:
            break
        s = u
    return path, viable


def one_map(seed):
    rng = random.Random(seed)
    root, bridge, correct, trans, counts = make_map(rng)
    initial, memory = awake_sessions(rng, root, bridge, trans, counts)
    shuffled = rng.sample(memory, len(memory))
    corrupted = list(memory)
    destinations = rng.sample([x[2] for x in memory[:4]], 4)
    for i, (s, a, _, r, d) in enumerate(memory[:4]):
        corrupted[i] = (s, a, destinations[i], r, d)
    many = shuffled + [edge for _ in range(3) for edge in rng.sample(memory, len(memory))]
    sequences = {"sleep": list(backwards(memory)), "awake": [],
                 "order_shuffle": shuffled, "link_shuffle": list(backwards(corrupted)),
                 "shuffle_four": many}
    assert len(sequences["sleep"]) == len(shuffled) == len(sequences["link_shuffle"]) == 16
    learned = {}
    for arm, seq in sequences.items():
        learned[arm] = initial.copy()
        for edge in seq:
            backup(learned[arm], edge, counts)
    # Reconstruct a fresh table from a portable sequence of numbers, no replay store.
    packed = [(s, a, q) for (s, a), q in sorted(learned["sleep"].items())]
    learned["cold_restart"] = {(s, a): q for s, a, q in packed}
    learned.update(sleep_search=learned["sleep"], awake_search=learned["awake"])
    model = {(s, a): (u, r, d) for s, a, u, r, d in memory}
    results, paths = {}, {}
    for arm in ARMS:
        e = .55 - len(memory)*.001  # Matched 16-tick rest, including zero-replay arm.
        path, viable = rollout(root, trans, counts, learned[arm],
                               model if arm.endswith("_search") else {}, e)
        results[arm] = [path[0][1], viable]
        paths[arm] = path
    assert paths["sleep"] == paths["cold_restart"]
    return {"correct": correct, "first_and_viable_steps": results}


def run(seeds):
    blocks = []
    for seed in seeds:
        maps = [one_map(seed*1000+i) for i in range(MAPS)]
        scores = {}
        for arm in ARMS:
            vals = [m["first_and_viable_steps"][arm] for m in maps]
            scores[arm] = {"first": fmean(a == m["correct"] for (a, _), m in zip(vals, maps)),
                           "hvs": fmean(v/WINDOW for _, v in vals)}
        blocks.append({"seed": seed, "scores": scores, "maps": maps})
    summary = {arm: {m: fmean(b["scores"][arm][m] for b in blocks) for m in ("first", "hvs")}
               for arm in ARMS}
    contrasts = {f"{metric}_vs_{arm}": [b["scores"]["sleep"][metric] - b["scores"][arm][metric]
                                         for b in blocks]
                 for metric, arms in (("first", ("awake", "order_shuffle", "link_shuffle")),
                                      ("hvs", ("awake", "order_shuffle"))) for arm in arms}
    return {"blocks": blocks, "summary": summary, "contrasts": contrasts,
            "maps_per_block": MAPS, "waking_observations_per_map": 16,
            "morning_food_events": 0, "waking_complete_paths": 0, "closed_loop_steps": WINDOW,
            "cold_restart_exact_traces": MAPS*len(blocks),
            "replay_updates": dict(sleep=16, awake=0, order_shuffle=16, link_shuffle=16,
                                   cold_restart=16, sleep_search=16, awake_search=0, shuffle_four=64)}
