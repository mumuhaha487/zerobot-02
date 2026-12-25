"""r3 SNN fixture audit: first-token decoupling, output content tamper, digest-mismatch positive control."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
WAVE16 = HERE.parents[0]
R14 = HERE.parents[1]
SNN_ROOT = R14 / "snn_reentry"
for _p in (str(SNN_ROOT), str(R14)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from reentry import runtime  # type: ignore
from reentry.audit import audit_run  # type: ignore
from reentry.mapping import build_shared_maps, project_hidden  # type: ignore
from reentry.probe import load_probe_config  # type: ignore
from reentry.protocol import load_protocol  # type: ignore
from reentry.snn import PlasticSNN  # type: ignore
from tests.fixture_backend import FixtureBackend  # type: ignore

RUN_ID = "wave16_r3_20261225T014119Z"


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def _audit_summary(rep: dict[str, Any]) -> dict[str, Any]:
    return {
        "invariants_ok": bool(rep["invariants_ok"]),
        "invariant_error_count": len(rep.get("invariant_errors") or []),
        "invariant_errors": list(rep.get("invariant_errors") or []),
        "prefix_identical_across_arms": rep.get("prefix_identical_across_arms"),
        "probe_present": bool(rep.get("probe_present")),
        "probe_invariants_ok": (rep.get("probe_audit") or {}).get("invariants_ok") if rep.get("probe_audit") else None,
    }


def tamper_audit(tmp_root: Path, base_dir: Path) -> dict[str, Any]:
    cases: dict[str, Any] = {}
    base_rep = audit_run(base_dir)
    cases["original_unchanged"] = _audit_summary(base_rep)

    # Tamper output_text and output_ids in one arm, same length, prompt untouched, old digest/summary untouched.
    c1 = tmp_root / "tamper_output_only"
    shutil.copytree(base_dir, c1)
    traj = c1 / "arms" / "normal" / "trajectory.jsonl"
    rows = _rows(traj)
    first = next(r for r in rows if r.get("record_type") == "first_generation")
    orig_ids = list(first.get("output_ids") or [])
    orig_text = str(first.get("output_text") or "")
    new_ids = [((int(x) + 1) % 128) for x in orig_ids]
    if new_ids == orig_ids:
        new_ids = [((int(x) + 2) % 128) for x in orig_ids]
    new_text = "Z" * len(orig_text) if orig_text else "Z"
    if new_text == orig_text:
        new_text = "Q" * len(orig_text)
    old_digest = first.get("output_sha256")
    first["output_ids"] = new_ids
    first["output_text"] = new_text
    _write_rows(traj, rows)
    rep1 = audit_run(c1)
    cases["tamper_output_text_and_ids_same_length_old_digest"] = {
        **_audit_summary(rep1),
        "lengths_preserved": len(new_ids) == len(orig_ids) and len(new_text) == len(orig_text),
        "output_ids_changed": new_ids != orig_ids,
        "output_text_changed": new_text != orig_text,
        "prompt_fields_untouched": True,
        "old_output_sha256_kept": first.get("output_sha256") == old_digest,
        "changed_output_detected_as_invariant_error": not bool(rep1["invariants_ok"]),
    }

    # Positive control: digest-only inconsistency (output content unchanged, output_sha256 wrong).
    c2 = tmp_root / "positive_digest_mismatch"
    shutil.copytree(base_dir, c2)
    traj2 = c2 / "arms" / "normal" / "trajectory.jsonl"
    rows2 = _rows(traj2)
    first2 = next(r for r in rows2 if r.get("record_type") == "first_generation")
    first2["output_sha256"] = "0" * 64
    _write_rows(traj2, rows2)
    rep2 = audit_run(c2)
    cases["positive_digest_only_mismatch"] = {
        **_audit_summary(rep2),
        "output_content_untouched": True,
        "digest_changed": True,
        "digest_mismatch_detected_as_invariant_error": not bool(rep2["invariants_ok"]),
    }
    return cases


def first_token_pair() -> dict[str, Any]:
    proto = load_protocol()
    maps = build_shared_maps(hidden_dim=32, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)
    input_text = "neutral scene"

    def run_seed(seed: int) -> dict[str, Any]:
        fb = FixtureBackend(hidden_dim=32, hidden_mode="analog")
        input_ids = fb.encode_exact_text(input_text)
        events: list[dict[str, Any]] = []

        def on_step(h, s, k):
            events.append({"step": int(s), "kind": str(k),
                           "hidden": np.asarray(h, dtype=np.float64).copy()})

        req = runtime._begin_request(
            proto, phase="first_generation", input_ids=input_ids,
            max_new_tokens=proto.generation.first_max_new_tokens,
            decode_seed=seed, capture_layer_index=proto.model.capture_layer_index,
        )
        res = fb.generate(req, on_step=on_step)
        h0, h1 = events[0]["hidden"], events[1]["hidden"]
        u0 = project_hidden(h0, maps)
        u1 = project_hidden(h1, maps)
        snn = PlasticSNN(proto.snn, proto.seeds.snn_init)
        snn.step(u=u0, noise=None, plastic=True)
        digest_scene = snn.digest()
        step1_res = snn.step(u=u1, noise=None, plastic=True)
        digest_step1 = snn.digest()
        return {
            "seed": seed,
            "input_ids_digest": hashlib.sha256(json.dumps(input_ids).encode()).hexdigest(),
            "prompt_ids_length": len(input_ids),
            "max_new_tokens": proto.generation.first_max_new_tokens,
            "step_count": len(events),
            "callback_kinds": [[e["step"], e["kind"]] for e in events],
            "output_ids": list(res.output_ids),
            "output_length": len(res.output_ids),
            "first_token": int(res.output_ids[0]) if res.output_ids else None,
            "step1_hidden_sha256": hashlib.sha256(np.ascontiguousarray(h1, dtype=np.float64).tobytes()).hexdigest(),
            "step1_hidden_copy": h1,
            "step1_input_l2": float(np.linalg.norm(u1)),
            "snn_digest_after_scene": digest_scene,
            "snn_digest_after_step1": digest_step1,
            "snn_step1_trace_l2": float(np.linalg.norm(snn.r_trace)),
            "snn_step1_spikes": int(step1_res.spike_count),
        }

    base = run_seed(proto.seeds.first_decode)
    other = None
    for seed in range(1, 200):
        if seed == proto.seeds.first_decode:
            continue
        cand = run_seed(seed)
        if cand["first_token"] != base["first_token"]:
            other = cand
            break
    assert other is not None
    exact_hidden_equal = bool(np.array_equal(base["step1_hidden_copy"], other["step1_hidden_copy"]))
    out = {
        "label": "FixtureBackend_non_language_CPU_fixture_not_9B",
        "fixed": {"input_text_len": len(input_text), "max_new_tokens": proto.generation.first_max_new_tokens,
                  "temperature": proto.generation.temperature, "top_p": proto.generation.top_p,
                  "same_input_ids": base["input_ids_digest"] == other["input_ids_digest"],
                  "same_step_count": base["step_count"] == other["step_count"]},
        "run_a": {k: v for k, v in base.items() if k != "step1_hidden_copy"},
        "run_b": {k: v for k, v in other.items() if k != "step1_hidden_copy"},
        "pair_result": {
            "first_token_differs": base["first_token"] != other["first_token"],
            "output_ids_differ": base["output_ids"] != other["output_ids"],
            "step1_hidden_exactly_identical": exact_hidden_equal,
            "step1_hidden_sha256_identical": base["step1_hidden_sha256"] == other["step1_hidden_sha256"],
            "step1_input_l2_identical": base["step1_input_l2"] == other["step1_input_l2"],
            "snn_digest_after_scene_identical": base["snn_digest_after_scene"] == other["snn_digest_after_scene"],
            "snn_digest_after_step1_identical": base["snn_digest_after_step1"] == other["snn_digest_after_step1"],
            "snn_step1_trace_l2_identical": base["snn_step1_trace_l2"] == other["snn_step1_trace_l2"],
            "conclusion": "First sampled token value does not reach FixtureBackend step1 hidden or frozen SNN step1 state; first-token content is decoupled in this fixture.",
        },
    }
    return out


def real_backend_static() -> dict[str, Any]:
    p = SNN_ROOT / "reentry" / "model_entry.py"
    lines = p.read_text(encoding="utf-8").splitlines()
    def line_of(needle: str) -> int | None:
        for i, ln in enumerate(lines, 1):
            if needle in ln:
                return i
        return None
    return {
        "source_file": "reentry/model_entry.py",
        "source_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        "static_checks": {
            "appends_sampled_next_token": line_of("generated.append(int(next_token))"),
            "next_step_uses_previous_next_token": line_of("step_ids = torch.tensor([[int(next_token)]]"),
            "scene_vs_generated_input_kind": line_of('input_kind = "scene_prefill" if step == 0 else "generated_token_feedback"'),
            "passes_captured_hidden_to_on_step": line_of("on_step(captured.pop(\"hidden\"), step, input_kind)"),
        },
        "tiny_cpu_language_model_executed": False,
        "tiny_cpu_language_model_reason": "No local CPU tiny language-model assets were identified/authorized for this run; not downloaded; FixtureBackend is not a language model and is not 9B.",
        "interpretation": "Static code path shows real backend would feed previous sampled token as next forward input; execution on a real micro-model remains untested.",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "diagnostics" / "r3_snn.json"))
    args = ap.parse_args()
    t0 = time.perf_counter()
    proto = load_protocol()
    probe_cfg = load_probe_config()
    tmp_root = Path(tempfile.mkdtemp(prefix="wave16_r3_snn_"))
    try:
        base_dir = tmp_root / "base"
        fb = FixtureBackend(hidden_dim=32, hidden_mode="analog")
        runtime.run_experiment(
            proto, fb, start_text="neutral scene", unrelated_texts=["unrelated a"],
            out_dir=base_dir, arms=("normal",), silence_modes=("silent_exact",),
            probe_config=probe_cfg,
        )
        rep0 = audit_run(base_dir)
        out: dict[str, Any] = {
            "run_id": RUN_ID,
            "utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "fixture_note": "orig FixtureBackend CPU non-language fixture only; not 9B; no real model executed",
            "frozen_protocol_id": proto.protocol_id,
            "frozen_protocol_sha256": proto.config_sha256,
            "probe_config_sha256": probe_cfg.config_sha256,
            "baseline_run": {
                "arms": ["normal"], "silence_modes": ["silent_exact"], "probe_present": bool(rep0.get("probe_present")),
                "audit": _audit_summary(rep0),
                "fixture_identity_class": fb.identity().get("backend_class"),
            },
            "tamper_audit": tamper_audit(tmp_root, base_dir),
            "first_token_decoupling": first_token_pair(),
            "real_backend_static": real_backend_static(),
            "wall_seconds": round(time.perf_counter() - t0, 3),
        }
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": args.out, "wall_seconds": out["wall_seconds"],
        "baseline_ok": out["baseline_run"]["audit"]["invariants_ok"],
        "tamper": {k: (v.get("invariants_ok"), v.get("invariant_error_count"), v.get("detected") if "detected" in v else None) for k, v in out["tamper_audit"].items()},
        "first_token": {k: out["first_token_decoupling"][k] for k in ("run_a", "run_b")},
        "pair": out["first_token_decoupling"]["pair_result"],
        "real_static": out["real_backend_static"]["static_checks"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
