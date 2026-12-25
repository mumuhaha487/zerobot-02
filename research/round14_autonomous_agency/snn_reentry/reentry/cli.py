"""Command-line entry for the real-model experiment (not run in this offline task).

The formal entry constructs ONLY FormalBackend (explicit local assets, offline,
frozen, no fallback).  Missing assets/dependencies produce an explicit JSON
failure and a non-zero exit code.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from .model_entry import FormalBackend
from .protocol import (
    ARMS,
    SILENCE_MODES,
    EmptyStartInputError,
    FormalAssetError,
    MissingDependencyError,
    ProtocolError,
    load_protocol,
)
from .runtime import run_experiment


def _write_failure(out_dir: Path, payload: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "failure.json"
    if not path.exists():
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Real-model entry for snn_reentry (explicit local assets only; natural v2 mode + optional external content probe)"
    )
    parser.add_argument("--model-path", required=True, help="explicit local directory of 01-ai/Yi-1.5-9B Base")
    parser.add_argument("--adapter-path", required=True, help="explicit local directory of v18 PEFT LoRA adapter")
    parser.add_argument("--start-text-file", required=True, help="exact UTF-8 neutral-scene text for first generation")
    parser.add_argument("--unrelated-text-file", action="append", required=True,
                        help="exact UTF-8 unrelated experience text; repeat for multiple experiences")
    parser.add_argument("--out-dir", required=True, help="new or empty output run directory (never overwritten)")
    parser.add_argument("--arms", default=",".join(ARMS),
                        help="comma-separated arms (default: all five pre-registered v2 arms)")
    parser.add_argument("--silence-modes", default=",".join(SILENCE_MODES),
                        help="comma-separated silence modes (default: both pre-registered modes)")
    parser.add_argument("--content-probe", action="store_true", default=False,
                        help="opt-in external content probe after unrelated experiences (default: off; separate probe/ output; not autonomous activity)")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir).expanduser().resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        print(json.dumps({
            "ok": False, "error_type": "OutputDirectoryNotEmpty",
            "message": f"output directory is non-empty: {out_dir}", "fallback_used": False,
        }, ensure_ascii=False), file=sys.stderr)
        return 4

    try:
        start_path = Path(args.start_text_file)
        unrelated_paths = [Path(p) for p in args.unrelated_text_file]
        for p in [start_path, *unrelated_paths]:
            if not p.is_file():
                raise ProtocolError(f"text input file missing: {p}")
        start_text = start_path.read_text(encoding="utf-8")
        unrelated_texts = [p.read_text(encoding="utf-8") for p in unrelated_paths]
        if not start_text:
            raise EmptyStartInputError("start text file is empty; no text or BOS was inserted")
        if any(not t for t in unrelated_texts):
            raise EmptyStartInputError("an unrelated text file is empty; no text was inserted")
        proto = load_protocol()
        arms = tuple(x.strip() for x in args.arms.split(",") if x.strip())
        modes = tuple(x.strip() for x in args.silence_modes.split(",") if x.strip())
        if not arms or any(a not in ARMS for a in arms) or len(set(arms)) != len(arms):
            raise ProtocolError("invalid --arms selection")
        if not modes or any(m not in SILENCE_MODES for m in modes) or len(set(modes)) != len(modes):
            raise ProtocolError("invalid --silence-modes selection")
        probe_cfg = None
        if args.content_probe:
            from .probe import load_probe_config, validate_probe_config
            probe_cfg = load_probe_config()
            validate_probe_config(probe_cfg, proto)
    except EmptyStartInputError as exc:
        if out_dir.exists() and not any(out_dir.iterdir()):
            _write_failure(out_dir, {"ok": False, "error_type": type(exc).__name__,
                                     "message": str(exc), "fallback_used": False})
        print(json.dumps({"ok": False, "error_type": type(exc).__name__, "message": str(exc),
                          "fallback_used": False}, ensure_ascii=False), file=sys.stderr)
        return 22
    except ProtocolError as exc:
        print(json.dumps({"ok": False, "error_type": type(exc).__name__, "message": str(exc),
                          "fallback_used": False}, ensure_ascii=False), file=sys.stderr)
        return 22

    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        backend = FormalBackend.from_local_assets(args.model_path, args.adapter_path, proto, out_dir)
    except FormalAssetError as exc:
        payload = {"ok": False, "error_type": type(exc).__name__, "message": str(exc),
                   "fallback_used": False, "real_model_executed": False}
        _write_failure(out_dir, payload)
        print(json.dumps(payload, ensure_ascii=False), file=sys.stderr)
        return 20
    except MissingDependencyError as exc:
        payload = {"ok": False, "error_type": type(exc).__name__, "message": str(exc),
                   "fallback_used": False, "real_model_executed": False}
        _write_failure(out_dir, payload)
        print(json.dumps(payload, ensure_ascii=False), file=sys.stderr)
        return 21
    except ProtocolError as exc:
        payload = {"ok": False, "error_type": type(exc).__name__, "message": str(exc),
                   "fallback_used": False, "real_model_executed": False}
        _write_failure(out_dir, payload)
        print(json.dumps(payload, ensure_ascii=False), file=sys.stderr)
        return 22

    try:
        index = run_experiment(
            proto, backend,
            start_text=start_text,
            unrelated_texts=unrelated_texts,
            out_dir=out_dir,
            arms=arms,
            silence_modes=modes,
            probe_config=probe_cfg,
        )
    except EmptyStartInputError as exc:
        payload = {"ok": False, "error_type": type(exc).__name__, "message": str(exc),
                   "fallback_used": False, "real_model_executed": True}
        _write_failure(out_dir, payload)
        print(json.dumps(payload, ensure_ascii=False), file=sys.stderr)
        return 22
    except Exception as exc:
        payload = {"ok": False, "error_type": type(exc).__name__, "message": str(exc),
                   "fallback_used": False, "real_model_executed": True}
        _write_failure(out_dir, payload)
        print(json.dumps(payload, ensure_ascii=False), file=sys.stderr)
        return 30

    print(json.dumps({
        "ok": True,
        "out_dir": str(out_dir),
        "protocol_sha256": proto.config_sha256,
        "arms": list(arms),
        "silence_modes": list(modes),
        "content_probe": bool(probe_cfg),
        "probe_dir": str(out_dir / "probe") if probe_cfg is not None else None,
        "note": "Run logs are raw; audit separately with: python -m reentry.audit --run-dir <out_dir>",
        "arm_summary_keys": sorted(index.get("arm_summaries", {}).keys()),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
