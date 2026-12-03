"""Compile and run the single-thread A2 development, lock and held-out protocol."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics as st
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
CPP = HERE / "a2_engine.cpp"
ARMS = ("full", "short", "misaligned", "stabilizer", "scalar", "ctrnn")
DELAYS = (200, 1000, 4000)
GAINS = (0.72, 1.15)
DEV = tuple(range(4000, 4008))
FORMAL = tuple(range(4100, 4132))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(name, data):
    OUT.mkdir(exist_ok=True)
    path = OUT / ("a2_" + name + ".json")
    temp = path.with_suffix(".new")
    temp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def build(directory):
    cxx = os.getenv("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        raise RuntimeError("A2 requires a C++17 compiler (g++ or clang++ on PATH)")
    flags = ["-std=c++17", "-O3", "-ffp-contract=off"]
    exe = Path(directory) / ("a2.exe" if os.name == "nt" else "a2")
    subprocess.run([cxx, *flags, str(CPP), "-o", str(exe)], check=True)
    version = subprocess.check_output([cxx, "--version"], text=True).splitlines()[0]
    return exe, {"compiler": version, "flags": flags}


def call(exe, *args):
    return json.loads(subprocess.check_output([str(exe), *map(str, args)], text=True))


def block(exe, directory, seed, delay, gain):
    # Process exit destroys every fast state; the file has only 52 float32 per
    # non-scalar arm. Evaluation also starts fresh bodies for each new map.
    ckpt = Path(directory) / "a2_weights.bin"
    tr = call(exe, "train", seed, delay, gain, -1, ckpt)
    assert ckpt.stat().st_size == 52 * 4 * 5
    te = call(exe, "eval", seed, delay, gain, -1, ckpt)
    rows = []
    for i, (t, e) in enumerate(zip(tr, te, strict=True)):
        assert t["arm"] == e["arm"] == ARMS[i]
        assert t["params_end"] == e["params_start"] == e["params_end"]
        tm, em = t.pop("m"), e.pop("m")
        assert tm["opportunities"] == 128 * 11 and em["opportunities"] == 32 * 11
        assert tm["hvs_den"] == 128 * 240 and em["hvs_den"] == 32 * 240
        assert t["critic"] == e["critic"]
        rows.append({"seed": seed, "delay_ms": delay, "arm": t["arm"],
                     "train": tm, "eval": em, "train_audit": t, "eval_audit": e})
    for k in ("world_hash", "instant_observation_hash", "delivered_high", "hvs_num"):
        assert len({r["train"][k] for r in rows}) == 1, (seed, delay, k)
    for k in ("world_hash", "instant_observation_hash", "opportunities", "hit_den"):
        assert len({r["eval"][k] for r in rows}) == 1, (seed, delay, k)
    scalar = rows[4]
    assert scalar["eval"]["p_right_mean"] == .5
    return rows


def develop(exe, directory, compiler, tests):
    rows, scores, caps = [], [], []
    for gain in GAINS:
        subset = [r for seed in DEV for r in block(exe, directory, seed, 1000, gain)]
        rows.extend(dict(r, shared_gain=gain) for r in subset)
        scores.append(sum(r["eval"]["hvs_num"] for r in subset))
        caps.append(max(r[phase]["max_episode_work"] for r in subset for phase in ("train", "eval")))
    j = max(range(len(scores)), key=lambda i: (scores[i], -i))
    lock = {"version": 1, "engine_sha256": digest(CPP), "runner_sha256": digest(__file__),
            "development_seeds": list(DEV), "test_seeds": list(FORMAL), "primary_delay_ms": 1000,
            "scored_gains": list(GAINS), "pooled_comfort_counts": scores, "scored_denominator": len(DEV)*6*32*240,
            "selected_gain": GAINS[j], "selection": "maximize pooled 1 s six-arm comfort count; first candidate wins ties",
            "shared_work_cap_per_episode": max(caps),
            "cap_unit": "fixed source-level arithmetic and state operation charge; exp/logistic=16 units; no padding",
            "arm_training_maps": 128, "arm_frozen_maps": 32, "windows_per_map": 240,
            "opportunities_per_map": 11, "stored_body_parameter_bits": dict(zip(ARMS, (1664,1664,1664,1664,0,1664))),
            "body_kernel_tests": tests, **compiler}
    write("development", {"rows": rows})
    write("lock", lock)
    print("A2 locked:", GAINS[j], "pooled development comfort counts", scores, flush=True)
    return lock


def formal(exe, directory, lock):
    assert lock["engine_sha256"] == digest(CPP) and lock["runner_sha256"] == digest(__file__), "rerun development after any code edit"
    rows = []
    for seed in FORMAL:
        these = [r for d in DELAYS for r in block(exe, directory, seed, d, lock["selected_gain"])]
        for arm in ARMS:
            rr = [r for r in these if r["arm"] == arm]
            for phase in ("train", "eval"):
                for key in ("world_hash", "instant_observation_hash", "opportunities", "hit_den"):
                    assert len({r[phase][key] for r in rr}) == 1
        for r in these:
            assert all(r[phase]["max_episode_work"] <= lock["shared_work_cap_per_episode"] for phase in ("train", "eval"))
        rows.extend(these)
        if (seed-4099)%8==0:
            print("A2 completed held-out block", seed, flush=True)
    write("metrics", {"schema_version": 1, "lock_sha256": digest(OUT / "a2_lock.json"),
                       "arms": list(ARMS), "delays_ms": list(DELAYS), "rows": rows})
    summary = {}
    for d in DELAYS:
        summary[d] = {}
        for arm in ARMS:
            rr = [r for r in rows if r["delay_ms"] == d and r["arm"] == arm]
            ev = [r["eval"] for r in rr]
            def frac(num, den):
                n = sum(r[den] for r in ev)
                return sum(r[num] for r in ev)/n if n else None
            summary[d][arm] = {
                "hvs": frac("hvs_num","hvs_den"), "sustained_hit": frac("hit_num","hit_den"),
                "regret_per_map": sum(r["regret"] for r in ev)/(len(rr)*32),
                "post_regret_per_map": sum(r["post_reversal_regret"] for r in ev)/(len(rr)*32),
                "all_hit": frac("all_hits","opportunities"), "first_hit": frac("first_hit_num","first_hit_den"),
                "bound": frac("bound_num","bound_den"), "burst": frac("burst_num","neural_windows"),
                "silence": frac("silent_num","neural_windows"), "energy": st.mean(r["energy_mean"] for r in ev),
                "toxin": st.mean(r["toxin_mean"] for r in ev),
                **{phase+"_cycles_per_map": st.median(r[phase+"_audit"]["thread_cycles"]/(128 if phase=="train" else 32) for r in rr)
                   for phase in ("train","eval")},
                **{phase+"_us_per_map": st.median(r[phase+"_audit"]["wall_s"]*1e6/(128 if phase=="train" else 32) for r in rr)
                   for phase in ("train","eval")},
                **{phase+"_charged_per_map": st.mean((r[phase]["accounted_ordinary"] + 16*r[phase]["accounted_special"])/(128 if phase=="train" else 32) for r in rr)
                   for phase in ("train","eval")},
            }
    write("summary", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("all","development","formal","test"), default="all")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="zerobot-r2-a2-") as tmp:
        exe, compiler = build(tmp)
        tests = call(exe, "--selftest")
        if args.phase == "test":
            print(json.dumps(tests))
            return
        if args.phase in ("all","development"):
            lock = develop(exe, tmp, compiler, tests)
        else:
            lock = json.loads((OUT/"a2_lock.json").read_text(encoding="utf-8"))
        if args.phase in ("all","formal"):
            formal(exe, tmp, lock)


if __name__ == "__main__":
    main()
