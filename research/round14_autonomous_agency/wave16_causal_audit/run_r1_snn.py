"""r1 SNN CPU fixture audit: frozen config batches, tamper audit, identity, dtype branch."""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
R14 = HERE.parents[0]
SNN_ROOT = R14 / "snn_reentry"
if str(SNN_ROOT) not in sys.path:
    sys.path.insert(0, str(SNN_ROOT))

from reentry import runtime  # type: ignore
from reentry.audit import audit_run  # type: ignore
from reentry.branch import ModulationSpec, TorchActivationBranch  # type: ignore
from reentry.mapping import build_shared_maps  # type: ignore
from reentry.model_entry import FormalBackend, validate_local_assets  # type: ignore
from reentry.probe import load_probe_config  # type: ignore
from reentry.protocol import load_protocol, with_overrides  # type: ignore
from reentry.snn import PlasticSNN  # type: ignore
from tests.fixture_backend import FixtureBackend  # type: ignore

ALL_ARMS = ("normal", "cut_first_feedback", "scrambled_first_feedback", "call_no_branch", "matched_random_branch")


def _write_failure_path(p: Path, text: str) -> None:
    p.mkdir(parents=True, exist_ok=True)
    (p / "failure.json").write_text(text, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "diagnostics" / "r1_snn_cpu_audit.json"))
    args = ap.parse_args()
    t0 = time.perf_counter()
    proto = load_protocol()
    probe_cfg = load_probe_config()
    result: dict[str, Any] = {
        "run_id": "wave16_causal_audit_20261225T0115Z",
        "utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "frozen_protocol_id": proto.protocol_id,
        "frozen_protocol_sha256": proto.config_sha256,
        "probe_config_sha256": probe_cfg.config_sha256,
        "fixture_note": "CPU non-language FixtureBackend only; not real 9B and not research evidence",
    }
    tmp = Path(tempfile.mkdtemp(prefix="wave16_r1_snn_", dir=HERE))
    try:
        # Batch A: frozen five arms, both silence modes, explicit probe
        out_a = tmp / "batch_a_frozen"
        fb_a = FixtureBackend(hidden_dim=32, hidden_mode="analog")
        index_a = runtime.run_experiment(
            proto, fb_a, start_text="neutral scene", unrelated_texts=["unrelated a"],
            out_dir=out_a, arms=ALL_ARMS, silence_modes=("silent_exact", "background_noise"),
            probe_config=probe_cfg,
        )
        report_a = audit_run(out_a)
        probe_sum_a = json.loads((out_a / "probe" / "summary.json").read_text(encoding="utf-8"))
        arm_a = {}
        for arm, s in index_a["arm_summaries"].items():
            arm_a[arm] = {
                "aborted": s["aborted"],
                "first_generation": {k: s["first_generation"].get(k) for k in (
                    "status", "output_length_tokens", "finish_reason", "first_feedback_policy",
                    "first_feedback_scene_steps", "first_feedback_self_steps", "snn_time_steps_total",
                    "snn_spikes_total", "self_feedback_snn_spikes_total", "self_feedback_real_input_l2_sum",
                    "self_feedback_applied_input_l2_sum", "snn_digest_after",
                )},
                "unrelated_count": len(s["unrelated"]),
                "silences": [{k: x.get(k) for k in ("silence_mode", "steps_run", "internal_event", "event_step", "total_spikes", "reentry_status", "reentry_called")} for x in s["silences"]],
                "full_denominators": s["full_denominators"],
            }
        result["batch_a_frozen_all_arms_probe"] = {
            "arms": arm_a,
            "audit_invariants_ok": report_a["invariants_ok"],
            "audit_invariant_errors": report_a["invariant_errors"],
            "audit_prefix_identical_across_arms": report_a["prefix_identical_across_arms"],
            "probe_present": report_a["probe_present"],
            "probe_invariants_ok": report_a["probe_audit"]["invariants_ok"] if report_a["probe_audit"] else None,
            "probe_full_denominators": probe_sum_a["full_denominators"],
            "probe_effective_intervention": probe_sum_a["effective_intervention"],
            "sum_denominators": {
                "arms_declared": len(ALL_ARMS),
                "silence_modes": 2,
                "natural_model_calls_reported": sum(int(s["full_denominators"].get("model_calls_total", 0)) for s in index_a["arm_summaries"].values()),
                "probe_calls_total_external_only": probe_sum_a["full_denominators"]["external_probe_called_total"],
            },
        }

        # Batch B: zero-history (fixture hidden zero, no probe)
        out_b = tmp / "batch_b_zero_history"
        fb_b = FixtureBackend(hidden_dim=32, hidden_mode="zero")
        index_b = runtime.run_experiment(
            proto, fb_b, start_text="neutral scene", unrelated_texts=["unrelated a"],
            out_dir=out_b, arms=("normal",), silence_modes=("silent_exact", "background_noise"),
        )
        s_b = index_b["arm_summaries"]["normal"]
        result["batch_b_zero_history"] = {
            "first_feedback_self_steps": s_b["first_generation"]["first_feedback_self_steps"],
            "first_feedback_applied_l2": s_b["first_generation"]["self_feedback_applied_input_l2_sum"],
            "silences": [{k: x.get(k) for k in ("silence_mode", "steps_run", "internal_event", "event_step", "total_spikes", "reentry_status")} for x in s_b["silences"]],
            "full_denominators": s_b["full_denominators"],
        }

        # Batch C: no-learning control (diagnostic override only; a_plus=a_minus=0)
        proto_nl = with_overrides(proto, snn={"a_plus": 0.0, "a_minus": 0.0})
        out_c = tmp / "batch_c_no_learning"
        fb_c = FixtureBackend(hidden_dim=32, hidden_mode="analog")
        index_c = runtime.run_experiment(
            proto_nl, fb_c, start_text="neutral scene", unrelated_texts=["unrelated a"],
            out_dir=out_c, arms=("normal", "cut_first_feedback", "scrambled_first_feedback"),
            silence_modes=("background_noise",),
        )
        result["batch_c_no_learning_control"] = {
            "note": "diagnostic CPU control with a_plus=a_minus=0; frozen config file unchanged",
            "arms": {a: {
                "first_feedback_self_steps": s["first_generation"]["first_feedback_self_steps"],
                "snn_digest_after_first": s["first_generation"]["snn_digest_after"],
                "silences": [{k: x.get(k) for k in ("silence_mode", "steps_run", "internal_event", "event_step", "total_spikes", "reentry_status")} for x in s["silences"]],
                "full_denominators": s["full_denominators"],
            } for a, s in index_c["arm_summaries"].items()},
        }

        # Batch D: aborted first generation
        out_d = tmp / "batch_d_abort"
        fb_d = FixtureBackend(hidden_dim=32, fail_phase="first_generation")
        index_d = runtime.run_experiment(
            proto, fb_d, start_text="neutral scene", unrelated_texts=["unrelated a"],
            out_dir=out_d, arms=("normal",), silence_modes=("silent_exact", "background_noise"),
            probe_config=probe_cfg,
        )
        probe_sum_d = json.loads((out_d / "probe" / "summary.json").read_text(encoding="utf-8"))
        result["batch_d_aborted"] = {
            "arm": index_d["arm_summaries"]["normal"]["aborted"],
            "first_status": index_d["arm_summaries"]["normal"]["first_generation"]["status"],
            "full_denominators": index_d["arm_summaries"]["normal"]["full_denominators"],
            "probe_full_denominators": probe_sum_d["full_denominators"],
            "probe_effective": probe_sum_d["effective_intervention"],
        }

        # Tamper audit on copies of batch A
        def clone(name: str) -> Path:
            dst = tmp / name
            shutil.copytree(out_a, dst)
            return dst

        normal_dir = clone("tamper_normal")
        rep_normal = audit_run(normal_dir)

        prompt_tamper = clone("tamper_prompt_token")
        arm = "cut_first_feedback"
        traj_path = prompt_tamper / "arms" / arm / "trajectory.jsonl"
        rows = [json.loads(x) for x in traj_path.read_text(encoding="utf-8").splitlines() if x.strip()]
        for r in rows:
            if r.get("record_type") == "phase_start" and r.get("phase") == "first_generation":
                r["input_text_exact"] = str(r.get("input_text_exact", "")) + " [TAMPERED]"
                r["prompt_token_count"] = int(r.get("prompt_token_count", 0)) + 1
            if r.get("record_type") == "first_generation":
                ids = list(r.get("prompt_ids") or [])
                r["prompt_ids"] = ids + [127]
                r["prompt_sha256"] = "tampered-but-summary-unchanged"
        traj_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        rep_prompt = audit_run(prompt_tamper)

        out_tamper = clone("tamper_output_hash")
        traj_path2 = out_tamper / "arms" / "normal" / "trajectory.jsonl"
        rows2 = [json.loads(x) for x in traj_path2.read_text(encoding="utf-8").splitlines() if x.strip()]
        for r in rows2:
            if r.get("record_type") == "first_generation":
                r["output_sha256"] = "0" * 64
        traj_path2.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows2) + "\n", encoding="utf-8")
        rep_out = audit_run(out_tamper)

        result["tamper_audit"] = {
            "normal": {"invariants_ok": rep_normal["invariants_ok"], "prefix_identical": rep_normal["prefix_identical_across_arms"], "errors": rep_normal["invariant_errors"]},
            "prompt_token_tamper_old_summary": {
                "invariants_ok": rep_prompt["invariants_ok"], "prefix_identical": rep_prompt["prefix_identical_across_arms"],
                "errors": rep_prompt["invariant_errors"],
                "detected_prompt_or_token_change": bool((not rep_prompt["invariants_ok"]) or rep_prompt["prefix_identical_across_arms"] is False or any("prompt" in e.lower() or "token" in e.lower() for e in rep_prompt["invariant_errors"])),
            },
            "output_hash_tamper": {
                "invariants_ok": rep_out["invariants_ok"], "prefix_identical": rep_out["prefix_identical_across_arms"],
                "errors": rep_out["invariant_errors"],
                "detected_output_change": bool((not rep_out["invariants_ok"]) or rep_out["prefix_identical_across_arms"] is False),
            },
        }

        # Identity validation sufficiency (static + dummy local assets; no real model load)
        dummy = tmp / "dummy_assets"
        mp, apath = dummy / "model", dummy / "adapter"
        mp.mkdir(parents=True); apath.mkdir(parents=True)
        (mp / "config.json").write_text('{"model_type":"dummy","hidden_size":32}', encoding="utf-8")
        (mp / "tokenizer.json").write_text("{}", encoding="utf-8")
        (mp / "model.safetensors").write_bytes(b"not-a-real-model")
        (apath / "adapter_config.json").write_text("{}", encoding="utf-8")
        (apath / "adapter_model.safetensors").write_bytes(b"not-a-real-adapter")
        dummy_audit = validate_local_assets(mp, apath)
        missing_dep_error = ""
        try:
            FormalBackend.from_local_assets(mp, apath, proto, tmp / "formal_out")
        except Exception as exc:
            missing_dep_error = f"{type(exc).__name__}: {exc}"
        result["identity_validation"] = {
            "dummy_assets_accepted_by_validate_local_assets": bool(dummy_audit.get("model_path")),
            "dummy_model_weight_files": dummy_audit.get("model_weight_files"),
            "formal_load_attempt_error": missing_dep_error,
            "source_checks_present": [
                "explicit local dirs, config/tokenizer/weight files, adapter files",
                "before/after SHA-256 of model config.json and adapter config/weights",
                "adapter active name v18, trainable parameters=0, CUDA/NF4 required",
            ],
            "checks_missing": [
                "no expected base model_type/architectures/_name_or_path identity assertion",
                "no base weight file content hash vs expected v18/base manifest",
                "no tokenizer/vocab identity hash or revision/commit pin",
                "adapter provenance only via filename/hash logged, no trusted expected hash",
                "config_name_or_path in H3 metadata has empty commit hash",
            ],
        }

        # Dtype branch measurement at frozen parameters (real TorchActivationBranch CPU)
        hidden_dim = 4096
        maps = build_shared_maps(hidden_dim=hidden_dim, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)

        class DtypeLayer(torch.nn.Module):
            def __init__(self, dtype):
                super().__init__(); self.dtype = dtype
            def forward(self, x):
                return x.to(dtype=self.dtype)

        def run_branch(trace: np.ndarray, dtype: torch.dtype, activation: float):
            spec = ModulationSpec(mode="normal", snn_trace=np.asarray(trace, dtype=np.float64), maps=maps, branch=proto.branch)
            layer = DtypeLayer(dtype)
            x = torch.full((1, 1, hidden_dim), float(activation), dtype=torch.float32)
            base = layer(x)
            branch = TorchActivationBranch(layer, spec, 18)
            with branch:
                out = layer(x)
            stats = branch.stats()
            return {
                "dtype": str(dtype), "activation": activation,
                "output_changed": bool(not torch.equal(out, base)),
                "intervention_status": stats["intervention_status"],
                "measurement_available": stats["measurement_available"],
                "hook_calls": stats["hook_calls"],
                "max_observed_delta_norm": stats["max_observed_delta_norm"],
                "max_effective_delta_norm": stats["max_effective_delta_norm"],
                "effective_changed_calls": stats["effective_changed_calls"],
                "first_call": stats["first_call"],
            }

        s = PlasticSNN(proto.snn, proto.seeds.snn_init)
        s.v_mem[:] = 1.5
        s.step(u=None, noise=None, plastic=False)  # induce one spike
        for _ in range(512):
            s.step(u=None, noise=None, plastic=False)
        low_trace = s.r_trace.copy()
        low_bound = 20.0 * (0.95 ** 512)
        dtype_result = {
            "hidden_dim_diagnostic": hidden_dim,
            "frozen_gamma": proto.branch.gamma,
            "frozen_rank": proto.branch.rank,
            "low_trace_max": float(np.max(low_trace)),
            "low_trace_l2": float(np.linalg.norm(low_trace)),
            "analytic_per_element_bound": low_bound,
            "low_trace_fp16": run_branch(low_trace, torch.float16, 1.0),
            "low_trace_fp32": run_branch(low_trace, torch.float32, 1.0),
            "zero_trace_fp16": run_branch(np.zeros(proto.snn.n_neurons), torch.float16, 1.0),
            "positive_control_trace_ones_fp16": run_branch(np.ones(proto.snn.n_neurons), torch.float16, 1.0),
            "positive_control_trace_ones_fp32": run_branch(np.ones(proto.snn.n_neurons), torch.float32, 1.0),
        }
        dtype_result["signal_effective_in_fp16_for_512_step_trace"] = bool(dtype_result["low_trace_fp16"]["output_changed"])
        result["dtype_branch_measurement"] = dtype_result
        result["wall_seconds"] = round(time.perf_counter() - t0, 3)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": args.out,
        "wall_seconds": result.get("wall_seconds"),
        "batch_a_audit_ok": result["batch_a_frozen_all_arms_probe"]["audit_invariants_ok"],
        "prompt_tamper_detected": result["tamper_audit"]["prompt_token_tamper_old_summary"]["detected_prompt_or_token_change"],
        "output_tamper_detected": result["tamper_audit"]["output_hash_tamper"]["detected_output_change"],
        "low_trace_fp16": result["dtype_branch_measurement"]["low_trace_fp16"]["intervention_status"],
        "pos_ctrl_fp16": result["dtype_branch_measurement"]["positive_control_trace_ones_fp16"]["intervention_status"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
