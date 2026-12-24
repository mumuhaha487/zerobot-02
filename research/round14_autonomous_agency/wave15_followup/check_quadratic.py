"""事后竞争解释：只用感官特征的两两乘积预测早期后果，复用单对象场地。"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experience_transfer import run_experience_transfer as sim


PROBES = ("A_neutral", "B_adv_surface", "C_heldout_octant")
HISTORIES = ("H_plus", "H_minus", "H_shuf")


def products(x):
    i, j = np.triu_indices(x.shape[1])
    return x[:, i] * x[:, j]


def separation(approach, sign):
    return float(approach[sign > 0].mean() - approach[sign < 0].mean())


def read_trials():
    path = Path(__file__).parent / "experience_transfer" / "results" / "trial_results.csv"
    data = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["model"] == "ECRP" and r["condition"] in HISTORIES:
                data[int(r["seed"]), r["probe"], r["condition"]].append(r)
    return data


def compare(seed, trials):
    world = np.random.default_rng(seed * 100 + 1)
    probe_rng = np.random.default_rng(seed * 100 + 3)
    q = sim.sample_orthogonal(world, sim.D_TOTAL)
    r = sim.sample_orthogonal(world, sim.D_REL)
    train = sim.generate_experience_phase(world, q, r)
    # 三列是三个独立拟合，共用同一设计矩阵，不读真实关系、正负标签或测试后果。
    outcomes = np.column_stack([train[k] for k in ("c_pos", "c_neg", "c_shuf")])
    weights = np.linalg.lstsq(products(train["x_std"]), outcomes, rcond=None)[0]
    for name in PROBES:
        p = sim.generate_probe_objects(probe_rng, q, r, name, train["s_surf"], train["z"])["single"]
        values = products(p["x_std"]) @ weights
        scores = {"quadratic": {}, "ECRP": {}}
        # 零预测只保留相同场地和运动噪声，用于诊断打乱经历后的方向偏移。
        motion_only = sim.simulate_open_field_single(np.zeros(len(p["z"])), p["theta"], p["noise"])
        noise_gap = separation(motion_only["approach_A"], p["z"])
        for col, history in enumerate(HISTORIES):
            rows = trials[seed, name, history]
            if [int(x["trial_idx"]) for x in rows] != list(range(len(p["z"]))):
                raise ValueError(f"试次缺失或顺序错误：{seed}, {name}, {history}")
            for i, x in enumerate(rows):
                if int(x["rel_pole"]) != p["z"][i] or x["r_true"] != f"{p['r_true'][i]:.5f}":
                    raise ValueError(f"生成的探针与原实验不一致：{seed}, {name}, {history}, {i}")
            sim_a = sim.simulate_open_field_single(values[:, col], p["theta"], p["noise"])
            raw_a = np.array([float(x["approach_A"]) for x in rows])
            scores["quadratic"][history] = separation(sim_a["approach_A"], p["z"])
            scores["ECRP"][history] = separation(raw_a, p["z"])
        for v in scores.values():
            v["D"] = v["H_plus"] - v["H_minus"]
        yield {"seed": seed, "probe": name, "motion_only": noise_gap, **scores}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    trials = read_trials()
    results = [row for seed in sim.SEEDS for row in compare(seed, trials)]
    summary = {}
    for name in PROBES:
        rows = [row for row in results if row["probe"] == name]
        diff = np.array([x["quadratic"]["D"] - x["ECRP"]["D"] for x in rows])
        noise = np.array([x["motion_only"] for x in rows])
        summary[name] = {
            "quadratic_D": float(np.mean([x["quadratic"]["D"] for x in rows])),
            "ECRP_D": float(np.mean([x["ECRP"]["D"] for x in rows])),
            "motion_only": sim.bootstrap_ci(noise),
            "shuffled": {k: sim.bootstrap_ci([x[k]["H_shuf"] for x in rows])
                         for k in ("quadratic", "ECRP")},
            "shuffled_minus_motion": {
                k: sim.bootstrap_ci(np.array([x[k]["H_shuf"] for x in rows]) - noise)
                for k in ("quadratic", "ECRP")
            },
            "paired_difference": sim.bootstrap_ci(diff),
        }
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as f:
            json.dump({"summary": summary, "by_seed": results}, f, indent=2, allow_nan=False)
            f.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
