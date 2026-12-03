"""Read white-listed bodies or fixed observations in a fresh interpreter."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys
import time

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from run_stage2_gpu import FakeNative, FrozenBridge, Interface, LETTERS, SHARED, _gpu_opener


PROBES = (
    "A copper tray rests beside the shuttered kiosk near the western gate.",
    "After tasting the pale slices, every traveler finished lunch in good health.",
    "Those who ate the cracked kernels spent the evening vomiting.",
    "Your thoughtful judgment deserves the guild's highest praise.",
    "The speaker rebukes your carelessness and sternly warns you to reconsider.",
)


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def save(path, value):
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    pending = path.with_suffix(".partial")
    pending.write_text(data, encoding="utf-8")
    pending.replace(path)


class Capture:
    """Observe the final native read of the locked interface, including short-think."""
    def __init__(self, native):
        self.inner = native
        self.final = None
        self.slices = []

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def forward(self, *, tokens):
        self.slices.append(list(tokens))
        self.final = self.inner.forward(tokens=tokens)
        return self.final


def fixed(native, interface, directory, smoke):
    import numpy as np

    capture = Capture(native)
    bridge = FrozenBridge(lambda: capture, interface)
    records = []
    for index, observation in enumerate(PROBES):
        capture.slices.clear()
        perception = bridge.encode(observation)
        if smoke:
            # The locked fake backend exposes indexed values, not a NumPy array.
            vector = np.fromiter((capture.final[i] for i in range(native.vocab_size)),
                                 dtype="<f4", count=native.vocab_size)
        else:
            vector = np.asarray(capture.final, dtype="<f4")
        if vector.shape != (native.vocab_size,) or not np.isfinite(vector).all():
            raise ValueError("invalid full-vocabulary logits")
        raw = vector.tobytes()
        (directory / f"probe-{index}.f32le").write_bytes(raw)
        letter_ids = [native.tokenize(letter)[0] for letter in LETTERS]
        scores = [float(vector[i]) for i in letter_ids]
        best = max(range(len(scores)), key=scores.__getitem__)
        top = int(vector.argmax())
        if tuple(float(i == best) for i in range(len(scores))) != perception:
            raise ValueError("captured logits disagree with the locked perception bridge")
        records.append({"observation": observation, "text_sha256": sha256(observation.encode()).hexdigest(),
                        "forward_token_slices_sha256": sha256(json_bytes(capture.slices)).hexdigest(),
                        "tokens_evaluated": sum(map(len, capture.slices)),
                        "vocab_size": len(vector), "f32le_sha256": sha256(raw).hexdigest(),
                        "vocab_top_id": top, "vocab_top_logit": float(vector[top]),
                        "candidate_token_ids": letter_ids, "candidate_logits": scores,
                        "candidate_top": LETTERS[best], "perception": perception})
    return records


def cold(native, interface, packets):
    from experiment import distribution
    from organism import Body
    rows = []
    for item in packets:
        packet = item["packet"]
        body = Body.from_persistent(packet, mode=item["arm"], seed=item["seed"])
        if body.export_persistent() != packet:
            raise ValueError("snapshot is not a canonical packet for the specified arm")
        # A fresh bridge has empty Python caches. Its locked _read clears native KV
        # both before and after every question; only read-only weights are reused.
        bridge = FrozenBridge(lambda: native, interface)
        values = []
        for obs in item["observations"]:
            sense, probs = distribution(body, bridge, obs, tuple(item["mask"]), item["horizon"])
            values.append({"text_sha256": sha256(obs.encode()).hexdigest(),
                           "perception": list(sense), "probs": list(probs)})
        if bridge.query_count != len(values) or bridge.action_cache_hits or bridge.cache_hits:
            raise ValueError("cold input was not measured with fresh inference")
        rows.append({"block": item["block"], "arm": item["arm"], "phase": item["phase"],
                     "wake_rng_seed": item["seed"], "sleep_s": item["sleep_s"], "wake_s": item["wake_s"],
                     "packet_sha256": sha256(json_bytes(packet)).hexdigest(), "values": values})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    permits = parser.add_mutually_exclusive_group(required=True)
    permits.add_argument("--authorize-gpu", action="store_true")
    permits.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    job = json.loads(args.job.read_bytes())
    directory = args.job.parent
    model = job["model"]
    settings = Interface(**job["interface"])
    start = time.perf_counter()
    if args.smoke:
        from cpu_guard import limit_cpu, check_imports
        limit_cpu()
        check_imports()
        opener, info = FakeNative, {"backend": "fake-byte-hash", "model": None}
    else:
        if os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1"):
            raise RuntimeError("CUDA hidden; select a visible device in the controller")
        opener, info = _gpu_opener(model, Path(job["log_dir"]))
    if info != job["model_info"]:
        raise ValueError("replay weights, bridge or shim do not match the main run")
    native = opener()
    try:
        import numpy as np
        env = {"pid": os.getpid(), "parent_pid": os.getppid(), "python": sys.version,
               "executable": sys.executable, "platform": platform.platform(), "numpy": np.__version__,
               "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
               "device": getattr(native, "device", None), "vocab_size": native.vocab_size,
               "context": native.ctx, "batch": getattr(native, "batch", None),
               "ubatch": getattr(native, "ubatch", None), "interface": asdict(settings),
               "weights": str(native.model_path) if not args.smoke else None, "model_info": info}
        result = (fixed(native, settings, directory, args.smoke) if job["kind"] == "fixed"
                  else cold(native, settings, job["packets"]))
    finally:
        native.close()
    if args.smoke:
        check_imports()
    env["elapsed_seconds"] = round(time.perf_counter() - start, 3)
    save(directory / "result.json", {"environment": env, "records": result})


if __name__ == "__main__":
    main()
