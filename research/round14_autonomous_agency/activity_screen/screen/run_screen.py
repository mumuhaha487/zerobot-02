"""Single frozen CPU run for exp04_activity_screen.

No parameter sweep, no CLI numeric overrides.  Writes raw time series and manifest
only; analysis is a separate read-only program (`analyze.py`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from .model import (
    LinearDecay,
    build_initial_params,
    load_config,
    load_stimuli,
    rng_from_seed,
    run_trial,
    sha256_bytes,
    sha256_json,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Single run of exp04_activity_screen_v1")
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "config" / "screen_config.json"))
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parents[1] / "raw"))
    args = parser.parse_args(argv)

    config_path = Path(args.config).resolve()
    out = Path(args.out_dir).resolve()
    if out.exists() and any(out.iterdir()):
        print(json.dumps({"ok": False, "error": "output directory is non-empty; refusing overwrite",
                          "out_dir": str(out)}, ensure_ascii=False), file=sys.stderr)
        return 4
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_config(config_path)
    cfg_bytes = config_path.read_bytes()
    cfg_sha = sha256_bytes(cfg_bytes)
    t0 = time.perf_counter()
    stim = load_stimuli(cfg)
    network_seeds = [int(x) for x in cfg["seeds"]["network_seeds"]]
    mechanisms = list(cfg["mechanisms"])
    stimuli_names = list(cfg["stimuli"])
    timing = cfg["timing"]
    quiet_steps = int(timing["quiet_steps"])
    n_neurons = int(cfg["network"]["n_exc"]) + int(cfg["network"]["n_inh"])
    noise_sigma = float(cfg["network"]["noise_sigma"])
    noise_base = int(cfg["seeds"]["noise_base"])

    initial_params_by_seed: dict[int, dict[str, Any]] = {}
    inputs_log: dict[str, Any] = {
        "screen_id": cfg["screen_id"],
        "config_sha256": cfg_sha,
        "stimulus_vectors": {
            "scene": [round(float(x), 12) for x in stim["scene"]],
            "interference": [round(float(x), 12) for x in stim["interference"]],
            **{k: [round(float(x), 12) for x in v] for k, v in stim["stimuli"].items()},
        },
        "norms": stim["norms"],
        "pairwise_cosines": stim["pairwise_cosines"],
        "network_seeds": network_seeds,
        "mechanisms": mechanisms,
        "seeds": {k: v for k, v in cfg["seeds"].items() if k != "network_seeds"},
        "per_seed": [],
    }
    for idx, net_seed in enumerate(network_seeds):
        init = build_initial_params(cfg, net_seed)
        initial_params_by_seed[idx] = init
        noise_seed = noise_base + idx
        noise_seq = rng_from_seed(noise_seed).normal(0.0, noise_sigma, size=(quiet_steps, n_neurons))
        initial_params_by_seed[idx]["noise_seq"] = noise_seq
        initial_params_by_seed[idx]["noise_seed"] = noise_seed
        inputs_log["per_seed"].append({
            "seed_index": idx,
            "network_seed": net_seed,
            "noise_seed": noise_seed,
            "noise_sha256": sha256_bytes(np.ascontiguousarray(noise_seq).tobytes()),
            "initial_w_rec_sha256": sha256_bytes(np.ascontiguousarray(init["w_rec_init"]).tobytes()),
            "input_weights_sha256": sha256_bytes(np.ascontiguousarray(init["input_weights"]).tobytes()),
            "n_connections": int(init["mask"].sum()),
            "weight_l1_sum": round(float(np.abs(init["w_rec_init"]).sum()), 8),
        })

    trajectories_path = out / "raw_trajectories.jsonl"
    linear_states: dict[str, np.ndarray] = {}
    trial_count = 0
    with trajectories_path.open("w", encoding="utf-8") as fh:
        for idx, net_seed in enumerate(network_seeds):
            init = initial_params_by_seed[idx]
            noise_seq = init["noise_seq"]
            noise_seed = int(init["noise_seed"])
            for stimulus_name in stimuli_names:
                for mechanism in mechanisms:
                    result = run_trial(
                        cfg, init,
                        mechanism=mechanism,
                        stimulus_name=stimulus_name,
                        scene_vec=stim["scene"],
                        early_vec=stim["stimuli"][stimulus_name],
                        interference_vec=stim["interference"],
                        noise_seq=noise_seq,
                        noise_seed=noise_seed,
                        seed_index=idx,
                    )
                    rec = result["record"]
                    rec["config_sha256"] = cfg_sha
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if result["linear_rows"] is not None:
                        linear_states[rec["trial_id"]] = np.asarray(result["linear_rows"], dtype=np.float64)
                    trial_count += 1

    npz_path = out / "raw_linear_states.npz"
    np.savez_compressed(npz_path, **linear_states)
    elapsed = time.perf_counter() - t0
    manifest = {
        "screen_id": cfg["screen_id"],
        "config_path": str(config_path),
        "config_sha256": cfg_sha,
        "status": "raw_run_completed",
        "trial_count": trial_count,
        "expected_trials": len(network_seeds) * len(stimuli_names) * len(mechanisms),
        "seeds_count": len(network_seeds),
        "stimuli_count": len(stimuli_names),
        "mechanisms": mechanisms,
        "quiet_conditions_per_trial": ["quiet_zero", "quiet_noise"],
        "quiet_condition_trials_total": trial_count * 2,
        "quiet_steps": quiet_steps,
        "aftereffect_steps": int(timing["aftereffect_steps"]),
        "simulation_wall_seconds": round(elapsed, 4),
        "budget_max_simulation_wall_seconds": float(cfg["budget"]["max_simulation_wall_seconds"]),
        "within_budget": bool(elapsed <= float(cfg["budget"]["max_simulation_wall_seconds"])),
        "trajectories_sha256": sha256_bytes(trajectories_path.read_bytes()),
        "linear_states_file": "raw_linear_states.npz",
        "linear_trial_count": len(linear_states),
        "raw_inputs_sha256": sha256_json(inputs_log),
        "no_real_model_or_thought_data": True,
        "no_parameter_sweep": True,
        "observation_scoring_feedback": False,
    }
    (out / "raw_inputs.json").write_text(json.dumps(inputs_log, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
