"""Check transfer, delayed plasticity, reset, gate, probe freeze and replay."""
import json
from pathlib import Path
import time

import numpy as np

from organism import Organism


def coupling_probe():
    # Isolate the two arrows. Input, action uniform and initial network are paired.
    rng = np.random.default_rng(7703)
    forward, backward = [], []
    for seed in range(7704, 7728):
        a, b, muted = [Organism(seed, m) for m in ("full", "noise", "full")]
        for m in (a, b, muted):
            m.learning = False
        for i in range(2):
            o = rng.uniform(.1, .9, 8)
            o[[4, 6]] = 2*o[[4, 6]]-1
            if i == 1:
                muted.feedback.fill(0.)
            x, y, z = [m.step(o, 0., .5, force=True) for m in (a, b, muted)]
            if i == 0:
                assert np.array_equal(x["body"], y["body"])
                assert np.array_equal(x["probs"], z["probs"])
                forward.append(.5*np.abs(x["probs"]-y["probs"]).sum())
            else:
                backward.append(np.abs(x["rate_hz"]-z["rate_hz"]).mean())
    assert min(forward) > 0 and np.mean(backward) > 0
    return {"network_seeds": [7704, 7727], "n_networks": len(forward),
            "immediate_film_probability_tv_mean": np.mean(forward),
            "next_window_reverse_current_rate_mae_hz_mean": np.mean(backward),
            "n_reverse_rate_changes": int(np.count_nonzero(backward))}


def run():
    seed = 20261203
    rng = np.random.default_rng(seed)
    obs = rng.uniform(.12, .86, (180, 8))
    obs[:, [4, 6]] = 2*obs[:, [4, 6]]-1
    reward = rng.uniform(-.23, .18, len(obs))
    uniforms = rng.random(len(obs))
    seq = list(zip(obs, reward, uniforms))
    a, b = Organism(seed, "full"), Organism(seed, "full")
    assert a.digest() == b.digest()
    initial = a.long_digest()
    wake, rates = [], []
    start = time.perf_counter()
    for i, inputs in enumerate(seq):
        p = a.step(*inputs)
        q = b.step(*inputs)
        assert np.array_equal(p["probs"], q["probs"]) and a.digest() == b.digest()
        assert np.isclose(p["probs"].sum(), 1) and np.isfinite(p["state"]).all()
        if not p["fire"]:
            assert p["action"] == 0 and p["entropy"] == 0
        if i == 0:
            assert a.long_digest() == initial
        wake.append(p["fire"])
        rates.append(p["rate_hz"])
    pair_s = time.perf_counter()-start
    assert initial != a.long_digest() and np.std(rates) > 0
    before = a.long_digest()
    a.terminal(-.5)
    assert before != a.long_digest()
    once = a.long_digest()
    a.terminal(-.5)
    assert once == a.long_digest()
    b.copy_long_from(a)
    b.reset_fast(13)
    a.reset_fast(13)
    assert a.digest() == b.digest()
    a.learning = False
    for inputs in seq:
        a.step(*inputs)
    a.terminal(-.5)
    assert once == a.long_digest()
    copied = Organism(seed, "full")
    body_start = copied.weight.copy()
    cortex_start = copied.actor.copy()
    copied.copy_long_from(a, "body")
    assert np.array_equal(copied.weight, a.weight) and not np.array_equal(copied.weight, body_start)
    assert np.array_equal(copied.actor, cortex_start)
    copied.copy_long_from(a, "cortex")
    assert np.array_equal(copied.actor, a.actor) and copied.long_digest() == once
    arms = {}
    for mode in ("full", "frozen", "scalar", "noise"):
        m = Organism(seed, mode)
        body0, cortex0 = m.weight.copy(), m.actor.copy()
        t = time.perf_counter()
        out = [m.step(*inputs) for inputs in seq]
        elapsed = time.perf_counter() - t
        changed = not np.array_equal(m.weight, body0)
        assert changed == (mode in ("full", "noise")) and not np.array_equal(m.actor, cortex0)
        if mode == "scalar":
            assert all(not np.any(x["rate_hz"]) for x in out)
        assert m.step(obs[0], 0., .43, force=True)["fire"]
        probe = obs[0].copy()
        probe[4] = .99
        assert m.step(probe, 0., .43)["external"] and m.step(probe, 0., .43)["fire"]
        arms[mode] = {"body_weights_changed": changed, "wake_fraction": np.mean([p["fire"] for p in out]),
                      "ms_per_window": 1000*elapsed/len(seq)}
    a = Organism(seed, "noise", 1)
    b = Organism(seed, "noise", 2)
    for inputs in seq:
        assert np.array_equal(a.step(*inputs)["probs"], b.step(*inputs)["probs"])
    return {"seed": seed, "windows": len(seq), "two_twins_with_hash_seconds": pair_s,
            "exact_replay": True, "exact_fast_reset_after_transfer": True,
            "first_window_no_reward_leak": True, "probe_weights_locked": True,
            "terminal_credit_once": True, "selective_transfer": True,
            "decoupled_versions_match": True, "regional_rate_hz": np.mean(rates, axis=0).tolist(),
            "two_arrow_probe": coupling_probe(),
            "arms": arms}


if __name__ == "__main__":
    result = json.dumps(run(), indent=2)
    print(result)
    out = Path(__file__).parent / "results" / "organism_checks.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(result+"\n", encoding="utf-8")
