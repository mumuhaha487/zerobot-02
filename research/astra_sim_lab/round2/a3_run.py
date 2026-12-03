"""Frozen-cortex paired histories, neutral sleep and fresh-process transplants."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import hashlib

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
N, K, M = 16, 8, 32
DT, TE, TM = .2, .35, .12
TC, TF, HALF = 1.8 * 3600, 18 * 3600, 240 * 3600
BASAL = .11 / 3600
RHO = math.exp(-DT / TM)
BOUND = 2.8
BITS = ["".join(b) for b in itertools.product("01", repeat=3)]
ARMS = ("ordered", "none", "shuffled")
ROWS = np.arange(N)


def frozen_head(n):
    # P(contact | winning spike is motor 0, motor 1).
    r = np.frombuffer(np.array([0., 1.], dtype="<f8").tobytes(), dtype="<f8")
    return np.broadcast_to(r, (n, 2))


def logits(w, x):
    return (w[:, :, 1] - w[:, :, 0]) @ x.T


def motor(u, readout):
    p = 1 / (1 + np.exp(-np.clip(u, -50, 50)))
    return readout[:, :1] * (1 - p) + readout[:, 1:] * p


def replay(w, memory, scale):
    # Ordered pair eligibility was laid down by an actual sensory/motor spike pair.
    w = w.copy()
    n = np.arange(len(w))
    for rec in memory.transpose(1, 0, 2):
        cue, act, gain, delta = rec.T
        key = (n, cue.astype(int), act.astype(int))
        w[key] = np.clip(w[key] + scale * gain * delta, -BOUND, BOUND)
    return w


def panels(seed):
    rng = np.random.default_rng(seed)
    perms, events = [], []
    for _ in range(8):
        order = rng.permutation(16)
        x = np.zeros((16, K))
        # Three afferent spikes on two channels, with fresh arrival jitter.
        for pos, target in enumerate(order):
            j, blend = divmod(target, 2)
            l = (j + (1, 3)[blend]) % K
            t = rng.uniform([17, 20, 7], [23, 26, 15])
            x[pos, j] = .55 * np.exp((t[:2] - 23) / 32).sum()
            x[pos, l] = .34 * np.exp((t[2] - 23) / 32)
        perms.append(np.argsort(order))
        events.append(x)
    return list(zip(perms, events))


PANELS = [panels(s) for s in (91371, 72031, 61298)]


def probe(w, mem, ro, panel_idx, recall=True):
    wr = replay(w, mem, .032) if recall else w
    values = [motor((1 - RHO) * logits(wr, x), ro)[:, perm]
              for perm, x in PANELS[panel_idx]]
    return np.mean(values, axis=0)


def train(seed):
    rng = np.random.default_rng(seed)
    w = np.zeros((N, K, 2))
    s = w.copy()
    e = w.copy()
    head = frozen_head(N)
    mem = np.zeros((N, M, 4))
    u, energy = np.zeros(N), np.full(N, 70.)
    low, alive = energy.copy(), np.ones(N, bool)
    gain_sum, loss_sum = np.zeros(N), np.zeros(N)
    contacts = np.zeros(N, int)
    counts = np.zeros((N, K, 4), int)
    # All eight share the same ecology law. There is no individual resource map.
    food_p = np.repeat([.73, .27], 8)
    for t in range(200):
        cue = rng.integers(0, K, N)
        tpre = rng.uniform(.014, .024, N)
        amp = np.exp((tpre - .021) / .032)
        drive = (w[ROWS, cue, 1] - w[ROWS, cue, 0]) * amp
        u = RHO * u + (1 - RHO) * drive
        # Independent competing exponential clocks; the sooner motor spike wins.
        rates = np.exp(np.stack([-u / 2, u / 2], axis=1))
        race = rng.exponential(size=(N, 2)) / rates
        winner = race.argmin(axis=1)
        act = (head[ROWS, winner] > .5).astype(int)
        tpost = .04 + np.minimum(.05, .004 * race.min(axis=1))
        contacts += act * alive
        food = rng.uniform(size=N) < food_p
        net_rest = -.025
        income = np.where(food, 1., -1.) * act
        attempted = net_rest + income - .035 * act
        next_energy = np.where(alive, np.clip(energy + attempted, 0, 140), energy)
        actual = next_energy - energy
        gain_sum += np.maximum(actual, 0)
        loss_sum += np.maximum(-actual, 0)
        delta = (actual - net_rest) * alive
        gain = np.exp(-(tpost - tpre) / .065 - (DT - tpost) / TE)
        e *= math.exp(-DT / TE)
        e[ROWS, cue, winner] += gain * alive
        w = np.clip(w + .34 * delta[:, None, None] * e, -BOUND, BOUND)
        s += (1 - math.exp(-DT / TC)) * (w - s) * alive[:, None, None]
        mem[:, t % M, :] = np.stack([cue, winner, gain * alive, delta], axis=1)
        counts[ROWS, cue, act * 2 + (food & (act == 1))] += alive
        energy = next_energy
        low = np.minimum(low, energy)
        alive &= energy > 0
    mem = np.roll(mem, -(200 % M), axis=1)
    return dict(w=w, s=s, e=e, u=u, energy=energy, mem=mem, ro=head), dict(
        energy_end=energy, energy_min=low, total_gains=gain_sum, total_losses=loss_sum,
        contacts=contacts, experience_counts=counts, deaths=int((~alive).sum()),
        frozen_readout_writeable=bool(head.flags.writeable))


def sleep_step(st, dt):
    # Exact solution for a coupled fast/slow pair and continuously consumed fuel.
    f, s = st["w"], st["s"]
    rate = 1 / TC + 1 / TF
    gap = (f - s) * (-np.expm1(-rate * dt)) / rate
    st["w"], st["s"] = f - gap / TF, s + gap / TC
    st["e"] = st["e"] * math.exp(-dt / TE)
    st["u"] = st["u"] * math.exp(-dt / TM)
    decay = math.exp(-dt / HALF)
    st["energy"] = np.maximum(0, st["energy"] * decay + BASAL * HALF * math.expm1(-dt / HALF))


def skip_test():
    rng = np.random.default_rng(3950)
    st = dict(w=rng.normal(size=(N, K, 2)), s=rng.normal(size=(N, K, 2)),
              e=rng.normal(size=(N, K, 2)), u=rng.normal(size=N),
              energy=rng.uniform(30, 90, N))
    short = {k: v.copy() for k, v in st.items()}
    tick = {k: v.copy() for k, v in st.items()}
    sleep_step(short, 2)
    # A separate 1-ms forward Euler integrator, not sleep_step(dt/2000).
    for _ in range(2000):
        gap = tick["w"] - tick["s"]
        tick["w"] -= .001 / TF * gap
        tick["s"] += .001 / TC * gap
        tick["e"] -= .001 / TE * tick["e"]
        tick["u"] -= .001 / TM * tick["u"]
        tick["energy"] -= .001 * (tick["energy"] / HALF + BASAL)
    zero, head = np.zeros((N, M, 4)), frozen_head(N)
    err = {k: float(np.max(np.abs(short[k] - tick[k]))) for k in st}
    p_err = max(float(np.max(np.abs(probe(short[k], zero, head, 0)
                                    - probe(tick[k], zero, head, 0)))) for k in ("w", "s"))
    # Raise the independently discretised 1-ms linear operator to 86.4M steps.
    a = np.array([[1 - .001/TF, .001/TF], [.001/TC, 1 - .001/TC]])
    at = np.linalg.matrix_power(a, 86_400_000)
    long = {k: v.copy() for k, v in st.items()}
    sleep_step(long, 86400)
    slow_24 = float(np.max(np.abs(long["s"] - (at[1, 0]*st["w"] + at[1, 1]*st["s"]))))
    energy_euler = (st["energy"] + BASAL*HALF) * (1 - .001/HALF)**86_400_000 - BASAL*HALF
    fuel_24 = float(np.max(np.abs(long["energy"] - energy_euler)))
    ok = max(err["s"], err["energy"], slow_24, fuel_24) < .001 and p_err < .01
    if not ok:
        raise RuntimeError(f"skip check failed: {err}, {slow_24}, {fuel_24}, {p_err}")
    return dict(independent_euler_ticks=2000, dt_ms=1, max_abs_2s=err, max_probe_probability=p_err,
                euler_matrix_24h_slow=slow_24, euler_24h_energy=fuel_24, passed=ok)


def sleep(initial, arm, seed):
    st = {k: v.copy() if k != "ro" else v for k, v in initial.items()}
    mem = st["mem"].copy()
    if arm == "shuffled":
        rng = np.random.default_rng([seed, 8809])
        for row in mem:
            row[:, 3] = rng.permutation(row[:, 3])
    t, wake = 0., 0
    reports = {}
    for hour in (0., 1., 6., 12., 18., 24.):
        now = hour * 3600
        sleep_step(st, now - t)
        if hour in (1., 24.):
            reports[str(int(hour))] = dict(
                p=probe(st["w"], st["mem"], st["ro"], 1), energy=st["energy"].copy(),
                deaths=int(np.sum(st["energy"] <= 0)), total_windows=int(now / DT),
                replay_windows=wake, passive_windows=int(now / DT) - wake,
                metabolic_loss=initial["energy"] - st["energy"],
                slow_norm=np.linalg.norm(st["s"], axis=(1,2)),
                fast_slow_max=float(np.max(np.abs(st["w"] - st["s"]))))
        t = now
        if hour != 24:
            # No events are skipped across a replay. Each recalled event costs one window.
            for j in range(M):
                if arm != "none":
                    fp = replay(st["w"], mem[:, j:j+1], .024)
                    st["w"] = np.where(st["energy"][:, None, None] > 0, fp, st["w"])
                    wake += 1
                sleep_step(st, DT)
                t += DT
    return st, reports


def cold_worker(src, dst):
    with np.load(src, allow_pickle=False) as z:
        if set(z.files) != {"slow", "episode", "readout"}:
            raise ValueError("cold-start whitelist violation")
        w0, mem, ro = (z[k].copy() for k in ("slow", "episode", "readout"))
    ro.flags.writeable = False
    if not np.array_equal(ro, frozen_head(len(ro))):
        raise ValueError("frozen readout differs from shared initialization")
    w = w0.copy()
    np.savez(dst, q1=probe(w, mem, ro, 1), q2=probe(w, mem, ro, 2),
             no_retrieval=probe(w, mem, ro, 1, False))


def cold_requests(states, seed, tmp):
    rng = np.random.default_rng([seed, 8756])
    pairs = {}
    pi = rng.permutation(8)
    pairs["cross"] = np.r_[8 + pi, np.argsort(pi)]
    halves = []
    for h in (0,8):
        cyc = rng.permutation(8)
        halves.append(h + np.roll(cyc, 1)[np.argsort(cyc)])
    pairs["within"] = np.concatenate(halves)
    assert (pairs["within"] != ROWS).all()
    specs, packs = [], [[], [], []]
    def push(key, *fields):
        specs.append(key)
        for p, f in zip(packs, fields):
            p.append(f.copy())
    for arm, st in states.items():
        s, m, r = st["s"], st["mem"], st["ro"]
        push((arm, "erase"), np.zeros_like(s), np.zeros_like(m), frozen_head(N))
        push((arm, "restore"), s, m, r)
        for kind, partner in pairs.items():
            for bits in BITS:
                fields = [v[partner] if b == "1" else v for v,b in zip((s,m,r),bits)]
                push((arm, kind, bits), *fields)
            # Exchange the slow array, then install the receiver's saved copy again.
            swapped = s[partner].copy()
            before = s.copy()
            swapped[:] = before
            push((arm, kind, "rescue"), swapped, m, r)
    n = len(specs)*N
    perm = rng.permutation(n)
    src, dst = tmp/"opaque.npz", tmp/"probabilities.npz"
    np.savez(src, **{name: np.concatenate(p)[perm] for name, p in
                     zip(("slow","episode","readout"), packs)})
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--cold", str(src),
                    str(dst)], check=True)
    with np.load(dst, allow_pickle=False) as out:
        unshuffle = np.argsort(perm)
        batches = {k: out[k][unshuffle].reshape(len(specs), N, 16) for k in out.files}
    pred = {key: {k:v[j] for k,v in batches.items()} for j,key in enumerate(specs)}
    return pairs, pred


def directed(p):
    return float(np.mean(p[:8]) - np.mean(p[8:]))


def mad(a, b):
    return float(np.mean(np.abs(a-b)))


def blind(gallery, qs, seed):
    rng = np.random.default_rng([seed,1201])
    records, accs, nulls = [], [], []
    for repeat, q in enumerate(qs):
        for h in (0,8):
            order = rng.permutation(8)
            dist = np.mean(np.abs(q[h:h+8,None] - gallery[h+order][None]), axis=2)
            nearest = np.isclose(dist, dist.min(axis=1,keepdims=True), rtol=0., atol=1e-12)
            share = nearest / nearest.sum(axis=1,keepdims=True)
            truth = np.argsort(order)
            credit = share[np.arange(8),truth]
            null = np.asarray([np.mean(share[np.arange(8), rng.permutation(truth)])
                               for _ in range(256)])
            records.append(dict(repeat=repeat, eco=h//8, gallery_order=order, distances=dist,
                                fractional_hits=credit, accuracy=float(credit.mean()),
                                shuffled_256_mean=float(null.mean())))
            accs.append(credit.mean())
            nulls.append(null)
    return dict(accuracy=float(np.mean(accs)), records=records,
                null_mean=float(np.mean(nulls)), null_replicates=np.mean(nulls, axis=0))


def scan(st):
    w = replay(st["w"], st["mem"], .032)
    # A fixed sensory blend with a separately varied push/pull afferent current.
    _, x = PANELS[0][0]
    perm = PANELS[0][0][0]
    base = logits(w,x[perm[0]:perm[0]+1])[:,0]
    b = np.linspace(-1.6, 1.6, 17)
    result = {}
    for dwell in (1,2):
        rho = RHO**dwell
        u, up, down, static = base + b[0], [], [], []
        for seq, dst in ((b,up),(b[::-1],down)):
            for val in seq:
                u = rho*u + (1-rho)*(base+val)
                dst.append(motor(u[:,None],st["ro"])[:,0])
        up, down = np.array(up), np.array(down[::-1])
        for val in b:
            static.append(motor((rho*base + (1-rho)*(base+val))[:,None],st["ro"])[:,0])
        static = np.asarray(static)
        diff = down - up
        # Equally spaced trapezoids divided by total stimulus width.
        area = lambda a: float(np.mean((a[1:]+a[:-1])*.5))
        result[str(dwell)] = dict(dwell_windows=dwell, bias=b, up=up.T, down=down.T,
            static=static.T, abs_area=area(np.abs(diff)), signed_area=area(diff),
            up_static_mad=mad(up, static), down_static_mad=mad(down,static))
    return result


def surgeries(pred, arm, kind, partner):
    host = pred[(arm,"restore")]["q1"]
    donor = host[partner]
    m, d0 = {}, mad(host, donor)
    for bits in BITS:
        q = pred[(arm,kind,bits)]["q1"]
        dj = mad(q,donor)
        m[bits] = dict(dj=dj, transfer=None if d0 == 0 else 1 - dj/d0,
                       per_recipient_mad=np.mean(np.abs(q-donor),axis=1),
                       probe_probabilities=q)
    rescue = mad(pred[(arm,kind,"rescue")]["q1"], host)
    gate = dict(d0=d0>=.10, transfer=m["100"]["transfer"] is not None
                and m["100"]["transfer"] >= .5, rescue=rescue<=.03)
    return dict(pairs=partner, d0=d0, matrix=m, rescue=rescue, gates=gate,
                passes=all(gate.values()), failure=[k for k,v in gate.items() if not v])


def run_block(seed, tmp):
    start = time.perf_counter()
    init, training = train(seed)
    other, _ = train(seed)
    g = probe(init["w"], init["mem"], init["ro"], 0)
    g_rep = probe(other["w"], other["mem"], other["ro"], 2)
    history_diff = mad(g,g_rep)
    states, sleeping = {}, {}
    for arm in ARMS:
        states[arm], sleeping[arm] = sleep(init,arm,seed)
    pairs, pred = cold_requests(states,seed,tmp)
    by_arm = {}
    for arm, st in states.items():
        s = sleeping[arm]
        original = s["24"]["p"]
        duplicated = {k: v.copy() for k,v in st.items()}
        sham = probe(duplicated["w"],duplicated["mem"],duplicated["ro"],1)
        p = pred[(arm,"restore")]
        full = p["q1"]
        erase = pred[(arm,"erase")]["q1"]
        identity = blind(g, [p["q1"],p["q2"]], seed)
        hysteresis = scan(st)
        score = {kind:surgeries(pred,arm,kind,partner) for kind,partner in pairs.items()}
        dt, d24 = directed(g), directed(full)
        restore_err, sham_err = mad(full,original), mad(sham,original)
        f, sl = hysteresis["1"], hysteresis["2"]
        d1 = dict(train_gap=dt>=.1, cold_gap=d24>=.1,
                  opposed=full[:8].mean()>.5>full[8:].mean(), same_history=history_diff<=.03,
                  loop_fast=f["abs_area"]>=.05, slow_same_direction=f["signed_area"]*sl["signed_area"]>0)
        d5 = dict(train_gap=dt>=.1, retention=dt>0 and d24/dt>=.70,
                  eight_way=identity["accuracy"]>=.50, erase=abs(directed(erase))<=.03,
                  restore=restore_err<=.03, survived=training["deaths"]==0 and s["24"]["deaths"]==0)
        joint = all(d1.values()) and all(d5.values())
        by_arm[arm] = dict(d_train=dt, d_1h=directed(s["1"]["p"]), d24=d24,
            retention=d24/dt if dt else None, eco_means=full.reshape(2,-1).mean(axis=1),
            sleep=s, q1=full, q2=p["q2"], no_retrieval=p["no_retrieval"],
            retrieval_mad=mad(full,p["no_retrieval"]), identity=identity, surgeries=score,
            erase_directed=directed(erase), erase_baseline_mad=mad(erase,.5),
            sham_mad=sham_err, restore_original_mad=restore_err,
            hysteresis=hysteresis, slow_also_over_005=sl["abs_area"]>=.05,
            d1_gates=d1, d5_gates=d5, d1_branch=all(d1[k] for k in
                  ("train_gap","cold_gap","opposed","same_history")), d1_pass=all(d1.values()),
            d5_pass=all(d5.values()), joint=joint, joint_cross=joint and score["cross"]["passes"],
            joint_within_cross=joint and score["cross"]["passes"] and score["within"]["passes"],
            failure=[f"D1.{k}" for k,v in d1.items() if not v] +
                    [f"D5.{k}" for k,v in d5.items() if not v])
    return dict(seed=seed, n_per_eco=8, active_training_windows=200, gallery=g,
                gallery_independent_replica=g_rep, same_history_error=history_diff, training=training,
                arms=by_arm, wall_s=time.perf_counter()-start)


def convert(v):
    if isinstance(v,np.ndarray):
        return np.round(v,8).tolist() if np.issubdtype(v.dtype, np.floating) else v.tolist()
    if isinstance(v,np.generic):
        return v.item()
    raise TypeError(str(type(v)))


def write(path,data):
    path.write_text(json.dumps(data, default=convert, allow_nan=False, separators=(",",":")),
                    encoding="utf-8")


def ci(values):
    a = np.asarray(values)
    rng = np.random.default_rng(314159)
    means = a[rng.integers(0,len(a),(10000,len(a)))].mean(axis=1)
    return dict(mean=float(a.mean()), ci95=np.quantile(means,[.025,.975]))


def summarize(blocks):
    by_arm = {}
    for arm in ARMS:
        rows = [b["arms"][arm] for b in blocks]
        agg = {k:ci([r[k] for r in rows]) for k in
               ("d_train","d_1h","d24","retention","retrieval_mad","restore_original_mad","sham_mad")}
        agg.update(
            identity=ci([r["identity"]["accuracy"] for r in rows]),
            label_shuffle=ci([r["identity"]["null_mean"] for r in rows]),
            fast_area=ci([r["hysteresis"]["1"]["abs_area"] for r in rows]),
            slow_area=ci([r["hysteresis"]["2"]["abs_area"] for r in rows]),
            training_deaths=sum(b["training"]["deaths"] for b in blocks),
            sleep_deaths=sum(r["sleep"]["24"]["deaths"] for r in rows),
            sleep_mean_energy_loss=ci([np.mean(r["sleep"]["24"]["metabolic_loss"]) for r in rows]),
            sleep_min_energy=float(min(np.min(r["sleep"]["24"]["energy"]) for r in rows)),
            erase_mad_max=max(r["erase_baseline_mad"] for r in rows),
            counts={k:sum(bool(r[k]) for r in rows) for k in
                    ("d1_branch","d1_pass","d5_pass","joint","joint_cross","joint_within_cross")},
            failure_counts={k:sum(k in r["failure"] for r in rows)
                            for k in sorted({k for r in rows for k in r["failure"]})})
        for kind in ("cross","within"):
            v = [r["surgeries"][kind] for r in rows]
            agg[kind] = dict(d0=ci([z["d0"] for z in v]),
                  transfer=ci([z["matrix"]["100"]["transfer"] for z in v]),
                  matrix={bits:ci([z["matrix"][bits]["dj"] for z in v]) for bits in BITS},
                  rescue_max=max(z["rescue"] for z in v),
                  count=sum(z["passes"] for z in v),
                  d0_qualified=sum(z["gates"]["d0"] for z in v))
        by_arm[arm]=agg
    pairs = {}
    for ctrl in ARMS[1:]:
        pairs[ctrl] = {k:ci([b["arms"]["ordered"][k] - b["arms"][ctrl][k]
                           for b in blocks]) for k in ("d24","retention")}
        pairs[ctrl]["identification"] = ci([b["arms"]["ordered"]["identity"]["accuracy"]
                                    - b["arms"][ctrl]["identity"]["accuracy"] for b in blocks])
    return by_arm,pairs


def figure(summary):
    a = summary["arms"]["ordered"]
    labels = ["D1 branch", "D1 incl. hysteresis", "D5 cold identity", "Cross-ecology slow swap",
              "Within-ecology slow swap","D1 + D5"]
    values = [a["counts"]["d1_branch"],a["counts"]["d1_pass"],a["counts"]["d5_pass"],
              a["cross"]["count"],a["within"]["count"],a["counts"]["joint"]]
    draw = ['<svg xmlns="http://www.w3.org/2000/svg" width="720" height="320" viewBox="0 0 720 320">',
            '<rect width="720" height="320" fill="white"/>',
            '<g font-family="Arial" fill="#152c30"><text x="20" y="32" font-weight="bold" font-size="20">A3 | Blocks passing predeclared thresholds</text>']
    for j,(lab,v) in enumerate(zip(labels,values)):
        y = 63 + 40*j
        draw += [f'<text x="20" y="{y+13}">{lab}</text>',
                 f'<rect x="245" y="{y}" width="360" height="15" fill="#e0e9e8"/>',
                 f'<rect x="245" y="{y}" width="{360*v/len(summary["seeds"])}" height="15" fill="#317c73"/>',
                 f'<text x="620" y="{y+13}">{v}/{len(summary["seeds"])}</text>']
    return "".join(draw+["</g></svg>"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cold", nargs=2)
    args = parser.parse_args()
    if args.cold:
        cold_worker(*args.cold)
        return
    start = time.perf_counter()
    check = skip_test()
    folder = OUT/"a3_blocks"
    folder.mkdir(parents=True,exist_ok=True)
    blocks, files = [], []
    sha = lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory(prefix="a3_cold_",dir=OUT) as td:
        for seed in range(4300,4332):
            block = run_block(seed,Path(td))
            path = folder / f"a3_{seed}.json"
            write(path,block)
            files.append(dict(path=f"a3_blocks/{path.name}",sha256=sha(path)))
            blocks.append(block)
    arms, paired = summarize(blocks)
    out = dict(seeds=[b["seed"] for b in blocks], check=check, arms=arms,
               ordered_minus_controls=paired, files=files, protocol_sha256=sha(HERE/"a3_protocol.md"),
               script_sha256=sha(Path(__file__)), wall_s=time.perf_counter()-start,
               frozen_head=[0,1], cold_subprocesses=len(blocks), probe_repeats_per_form=8,
               np_version=np.__version__, thread_limit=1)
    write(OUT/"a3.json",out)
    (OUT/"a3.svg").write_text(figure(out),encoding="utf-8")
    print("A3:",out["wall_s"],"s;",arms["ordered"]["counts"],flush=True)
    subprocess.run([sys.executable, "-B", str(HERE/"a3_verify.py")],check=True)


if __name__ == "__main__":
    main()
