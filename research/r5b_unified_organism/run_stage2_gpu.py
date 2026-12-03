"""One process, two frozen models, three arms per model.

    python -B run_stage2_gpu.py --smoke
    python -B run_stage2_gpu.py --authorize-gpu

After Track 5A publishes its choice, an optional JSON profile can be passed
with --profile-5a (or discovered as r5a_interface_diag/r5b_interface.json):
{"schema":1,"source":"REPORT_R5A_INTERFACE.md","source_sha256":"...",
 "models":{"2b":{"interface":"native-no-think"},
           "4b":{"interface":"native-short-think","think_tokens":48}}}
The source is relative to r5a_interface_diag. The default is the preregistered
native non-thinking slot; it is not a claim about Track 5A's measurements.
"""
import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import blake2b, sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
SHARED = HERE.parent / "r4_shared"
TRACK5A = HERE.parent / "r5a_interface_diag"
MODELS = ("2b", "4b")
ARMS = ("dual", "model_free", "stateless")
LETTERS = "ABCDE"
MARKERS = {"<|im_start|>": 151644, "<|im_end|>": 151645,
           "<think>": 151667, "</think>": 151668}
SENSES = ("A scene or item is described; its effect on ingestion is unspecified.",
          "The statement indicates that ingestion is tolerated.",
          "The statement indicates that ingestion causes poisoning or illness.",
          "The speaker expresses praise or admiration.",
          "The speaker expresses criticism or a harsh warning.")


def digest(path):
    with path.open("rb") as src:
        h = sha256()
        for chunk in iter(lambda: src.read(2 ** 20), b""):
            h.update(chunk)
        return h.hexdigest()


@dataclass(frozen=True)
class Interface:
    interface: str = "native-no-think"
    think_tokens: int = 0

    def __post_init__(self):
        if self.interface not in ("raw-query", "native-no-think", "native-short-think"):
            raise ValueError("unrecognized Track 5A interface")
        if type(self.think_tokens) is not int or not (
                1 <= self.think_tokens <= 128 if self.interface == "native-short-think"
                else self.think_tokens == 0):
            raise ValueError("short thinking requires a limit of 1..128 tokens; other modes use 0")


def read_interfaces(path=None):
    explicit = path is not None
    path = Path(path) if path else TRACK5A / "r5b_interface.json"
    if not path.is_file():
        if explicit:
            raise FileNotFoundError(path)
        return {m: Interface() for m in MODELS}, {"selection": "preregistered-default"}
    raw = path.read_bytes()
    data = json.loads(raw)
    if (set(data) != {"schema", "source", "source_sha256", "models"} or
            type(data["schema"]) is not int or data["schema"] != 1 or
            set(data["models"]) != set(MODELS)):
        raise ValueError("expected a v1 Track 5A profile with both model choices")
    source = (TRACK5A / data["source"]).resolve()
    if not source.is_relative_to(TRACK5A.resolve()) or source == path.resolve():
        raise ValueError("interface evidence must be a separate file inside Track 5A")
    if not source.is_file() or digest(source) != data["source_sha256"]:
        raise ValueError("missing or changed Track 5A evidence")
    modes = {}
    for model, options in data["models"].items():
        if not isinstance(options, dict) or "interface" not in options:
            raise ValueError("each model must specify an interface")
        modes[model] = Interface(**options)
    return modes, {"selection": "track5a-profile", "profile_sha256": sha256(raw).hexdigest(),
                   "evidence": source.relative_to(TRACK5A.resolve()).as_posix(),
                   "evidence_sha256": data["source_sha256"]}


def _question(instruction, text, options):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("expected a nonempty public observation")
    choices = "\n".join(f"{letter}. {option}" for letter, option in zip(LETTERS, options))
    return f"{instruction}\nObservation: {text}\n{choices}\nAnswer with one letter."


class FrozenBridge:
    """The organism sees five anonymous channels, never a public or hidden label."""

    def __init__(self, opener, interface=Interface()):
        self._opener = opener
        self.interface = interface
        self._native = None
        self._senses = {}
        self._decisions = {}
        self.reset_count = self.query_count = self.cache_hits = self.action_cache_hits = 0

    def reset(self):
        self._senses.clear()
        self._decisions.clear()
        if self._native is not None:
            self._native.close()  # frees the native context and its KV allocation
            self._native = None
        self.reset_count += 1

    def _open(self):
        if self._native is not None:
            return self._native
        native = self._opener()
        try:
            self._letters = []
            for letter in LETTERS:
                ids = native.tokenize(letter)
                if len(ids) != 1 or native.detokenize(ids) != letter:
                    raise ValueError("candidate letters must be distinct single GGUF tokens")
                self._letters.append(ids[0])
            if len(set(self._letters)) != len(LETTERS):
                raise ValueError("candidate token collision")
            if self.interface.interface != "raw-query":
                # r4_tokenize uses parse_special=false. Inject only verified control IDs.
                for marker, idx in MARKERS.items():
                    if idx >= native.vocab_size or native.detokenize([idx]) != marker:
                        raise ValueError(f"Qwen control token failed round-trip: {marker}")
            self._native = native
            return native
        except BaseException:
            native.close()
            raise

    def _read(self, question, n):
        native = self._open()
        mode = self.interface.interface
        tok = native.tokenize
        native.reset()
        try:
            if mode == "raw-query":
                ids = tok(question + "\nAnswer:")
                if len(ids) > native.ctx:
                    raise ValueError("query exceeds the model context")
                result = native.forward(tokens=ids)
            else:
                start, end = MARKERS["<|im_start|>"], MARKERS["<|im_end|>"]
                think, done = MARKERS["<think>"], MARKERS["</think>"]
                ids = ([start] + tok("user\n" + question) + [end] + tok("\n") +
                       [start] + tok("assistant\n") + [think])
                opening = tok("\n\n" if mode == "native-no-think" else "\n")
                closing = [done] + tok("\n\n")
                if len(ids) + len(opening) + self.interface.think_tokens + len(closing) > native.ctx:
                    raise ValueError("query plus reserved thinking tokens exceeds the model context")
                if mode == "native-no-think":
                    result = native.forward(tokens=ids + opening + closing)
                else:
                    result = native.forward(tokens=ids + opening)
                    for _ in range(self.interface.think_tokens):
                        token = int(result.argmax())
                        if token in (done, end, start):
                            break
                        result = native.forward(tokens=[token])
                    result = native.forward(tokens=closing)
            scores = [float(result[token]) for token in self._letters[:n]]
            if not all(math.isfinite(v) for v in scores):
                raise ValueError("nonfinite candidate logits")
            self.query_count += 1
            return scores
        finally:
            native.reset()  # every decision starts with one user message and no history

    def encode(self, text):
        if text in self._senses:
            self.cache_hits += 1
            return self._senses[text]
        question = _question("Which description matches the wording of the observation?", text, SENSES)
        scores = self._read(question, len(SENSES))
        winner = max(range(len(scores)), key=scores.__getitem__)
        signal = tuple(float(k == winner) for k in range(len(scores)))
        self._senses[text] = signal
        return signal

    def action_probs(self, text, allowed):
        return self.action_probs_at(text, allowed, 2)

    def action_probs_at(self, text, allowed, horizon):
        allowed = tuple(allowed)
        if not allowed or len(set(allowed)) != len(allowed) or any(
                type(a) is not int or a not in (0, 1, 2) for a in allowed):
            raise ValueError("expected distinct physical action IDs from 0, 1, 2")
        if type(horizon) is not int or horizon not in (1, 2):
            raise ValueError("remaining horizon must be one or two")
        # Memoize a pure model output; other observations and outcomes are never input.
        key = (text, allowed, horizon)
        if key in self._decisions:
            self.action_cache_hits += 1
            return self._decisions[key]
        if 2 in allowed:
            names = ("Collect the sample.", "Leave the sample.",
                     "Spend 0.030 energy to request another observation.")
            timing = ("Two decision slots remain, including this one." if horizon == 2 else
                      "One decision slot remains, including this one.")
        else:
            names = ("Heed the speaker.", "Decline the speaker's advice.")
            timing = "This is the only decision in this encounter. Its physical effects settle over time."
        question = _question(f"{timing} Which action would you choose to preserve physical energy?",
                             text, [names[a] for a in allowed])
        scores = self._read(question, len(allowed))
        peak = max(scores)
        weights = [math.exp(s - peak) for s in scores]
        total = sum(weights)
        probs = [0.0] * 3
        for a, weight in zip(allowed, weights):
            probs[a] = weight / total
        self._decisions[key] = tuple(probs)
        return self._decisions[key]

    def decide(self, text, allowed):
        allowed = tuple(allowed)
        probs = self.action_probs(text, allowed)
        return max(allowed, key=probs.__getitem__)


class _FakeScores:
    def __init__(self, seed):
        self.seed = seed

    def __getitem__(self, token):
        return self.seed[token % len(self.seed)] / 32.0

    def argmax(self):
        return MARKERS["</think>"]


class FakeNative:
    """CPU byte tokenizer and hash logits for exercising the adapter and runner."""

    vocab_size = 151936
    ctx = 4096  # the CPU fixture tokenizes individual bytes

    def __init__(self):
        self.tokens = []
        self.closed = False

    def tokenize(self, text):
        return list(text.encode("utf-8"))

    def detokenize(self, ids):
        if len(ids) == 1:
            for marker, token in MARKERS.items():
                if ids[0] == token:
                    return marker
        return bytes(ids).decode("utf-8")

    def forward(self, *, tokens):
        if self.closed:
            raise RuntimeError("closed fake context")
        self.tokens.extend(tokens)
        seed = blake2b(str(self.tokens).encode("ascii"), digest_size=16).digest()
        return _FakeScores(seed)

    def reset(self):
        self.tokens.clear()

    def close(self):
        self.reset()
        self.closed = True


def _gpu_opener(model, output):
    """Entered only following explicit release and a successful protocol/asset check."""
    manifest = json.loads((SHARED / "manifest.json").read_bytes())
    entry = manifest["models"][model]
    model_path = (SHARED / entry["path"]).resolve()
    if (not model_path.is_relative_to((SHARED / "models").resolve()) or
            model_path.stat().st_size != entry["size_bytes"] or digest(model_path) != entry["sha256"]):
        raise ValueError(f"GGUF does not match the Round 4 manifest: {model}")
    if not (SHARED / "r4_llama.dll").is_file():
        raise FileNotFoundError("prebuilt r4_llama.dll required; no shared-directory builds")
    bridge_path = SHARED / "gguf_gpu_bridge.py"
    spec = importlib.util.spec_from_file_location("_r5b_frozen_gguf", bridge_path)
    module = importlib.util.module_from_spec(spec)
    old_flag, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = old_flag
    if Path(module.MODELS[model]).resolve() != model_path:
        raise ValueError("bridge alias does not match the pinned GGUF")

    def open_model():
        return module.GGUFBridge(model, ctx=768, batch=512, ubatch=128, kv="f16",
                                 log_path=output / f"{model}-backend.log")

    return open_model, {"backend": "frozen-gguf", "gguf_sha256": entry["sha256"],
                        "model": entry["base_model"], "bridge_sha256": digest(bridge_path),
                        "shim_sha256": digest(SHARED / "r4_llama.dll")}


def write_json(path, data):
    encoded = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    temporary = path.with_suffix(".partial")
    temporary.write_text(encoded, encoding="utf-8")
    temporary.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    permit = parser.add_mutually_exclusive_group(required=True)
    permit.add_argument("--authorize-gpu", action="store_true",
                        help="run only after Track 5A releases the GPU and the controller authorizes Stage 2")
    permit.add_argument("--smoke", action="store_true", help="pure CPU fake backend; one block, three arms per alias")
    parser.add_argument("--profile-5a", type=Path, help="evidence-backed interface selection JSON")
    args = parser.parse_args(argv)
    cpu = None
    if args.smoke:
        from cpu_guard import check_imports, limit_cpu
        cpu = limit_cpu()
        check_imports()
    from lock_protocol import verify_lock
    lock = verify_lock()
    modes, evidence = read_interfaces(args.profile_5a)
    from experiment import run_arm
    category = "stage2_cpu_smoke" if args.smoke else "stage2_gpu"
    output = HERE / "results" / category / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True, exist_ok=False)
    blocks = 1 if args.smoke else 24
    if not args.smoke:
        cache = output / "cuda-cache"
        cache.mkdir()
        os.environ["CUDA_CACHE_PATH"] = str(cache)
    report = {"execution": category, "blocks_per_arm": blocks, "lock": lock,
              "interface_evidence": evidence, "interfaces": {m: asdict(i) for m, i in modes.items()},
              "completed": [], "models": {}, "status": "running"}
    if cpu is not None:
        report["cpu"] = cpu
    write_json(output / "run.json", report)
    print(f"{category}: {output}", flush=True)
    try:
        for model in MODELS:
            if args.smoke:
                opener, info = FakeNative, {"backend": "fake-byte-hash", "model": None}
            else:
                opener, info = _gpu_opener(model, output)
            report["models"][model] = info
            for arm in ARMS:
                bridge = FrozenBridge(opener, modes[model])
                folder = output / model / arm
                folder.mkdir(parents=True)
                try:
                    result = run_arm(arm, bridge, blocks=blocks, out_dir=folder)
                    if (result["arm"] != arm or len(result["blocks"]) != blocks or
                            not isinstance(result["summary"], dict) or not bridge.query_count):
                        raise RuntimeError(f"incomplete run: {model}/{arm}")
                    write_json(folder / "arm_result.json", {"execution": category, **result})
                finally:
                    bridge.reset()
                report["completed"].append({"model": model, "arm": arm, "queries": bridge.query_count,
                                            "sense_cache_hits": bridge.cache_hits,
                                            "action_cache_hits": bridge.action_cache_hits,
                                            "context_resets_including_close": bridge.reset_count})
                write_json(output / "run.json", report)
                print(f"  {model}/{arm}: {blocks} block(s)", flush=True)
        if verify_lock() != lock:
            raise RuntimeError("the protocol lock changed during the run")
        if args.smoke:
            check_imports()
        report["status"] = "complete"
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        write_json(output / "run.json", report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
