"""Stage 2 contract tests using the CPU byte-token fixture."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import run_stage2_gpu as stage


class RecordingNative(stage.FakeNative):
    def __init__(self):
        super().__init__()
        self.inputs = []
        self.forward_calls = []

    def tokenize(self, text):
        self.inputs.append(text)
        return super().tokenize(text)

    def forward(self, *, tokens):
        self.forward_calls.append(tokens[:])
        return super().forward(tokens=tokens)


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.contexts = []

        def open_context():
            native = RecordingNative()
            self.contexts.append(native)
            return native

        self.bridge = stage.FrozenBridge(open_context)
        self.addCleanup(self.bridge.reset)

    def test_anonymous_one_hot_and_native_role_markers(self):
        output = self.bridge.encode("An opaque scene.")
        self.assertEqual(sorted(output), [0, 0, 0, 0, 1])
        native = self.contexts[0]
        tokens, = native.forward_calls
        self.assertEqual(tokens.count(stage.MARKERS["<|im_start|>"]), 2)
        self.assertEqual(tokens.count(stage.MARKERS["<|im_end|>"]), 1)
        self.assertEqual(tokens.count(stage.MARKERS["<think>"]), 1)
        self.assertEqual(tokens.count(stage.MARKERS["</think>"]), 1)
        self.assertEqual(native.tokens, [])
        prompt = "\n".join(native.inputs).lower()
        for word in ("system", "spend", "request", "collect", "action", "reward"):
            self.assertNotIn(word, prompt)
        self.assertIn("An opaque scene.".lower(), prompt)

    def test_cold_reset_closes_context_and_forgets_cached_text(self):
        sentence = "Dappled fragments cover the prepared dish."
        before = self.bridge.encode(sentence)
        self.assertEqual(self.bridge.encode(sentence), before)
        self.assertEqual((self.bridge.query_count, self.bridge.cache_hits), (1, 1))
        self.bridge.reset()
        self.assertTrue(self.contexts[0].closed)
        self.assertEqual(self.bridge._senses, {})
        self.assertEqual(self.bridge.encode(sentence), before)
        self.assertEqual((len(self.contexts), self.bridge.query_count), (2, 2))

    def test_stateless_reads_only_one_observation_and_legal_actions(self):
        text = "You deserve a round of applause."
        first = self.bridge.action_probs(text, (0, 1))
        self.assertAlmostEqual(sum(first), 1)
        self.assertEqual(first[2], 0)
        self.assertIn(self.bridge.decide(text, (1, 0)), (0, 1))
        self.bridge.decide("An unrelated sample.", (0, 1, 2))
        self.assertEqual(self.bridge.action_probs(text, (0, 1)), first)
        self.assertEqual(self.bridge.action_cache_hits, 1)
        native = self.contexts[0]
        message = next(s for s in native.inputs if s.startswith("user\n") and text in s)
        self.assertIn(text, message)
        for hidden in ("sample", "ingestion", "reward", "unrelated", "request", "praise"):
            self.assertNotIn(hidden, message.lower())
        self.assertEqual(self.bridge._senses, {})
        self.assertEqual(native.tokens, [])
        self.bridge.reset()
        self.assertEqual(self.bridge._decisions, {})
        self.assertEqual(self.bridge.action_probs(text, (0, 1)), first)
        self.assertEqual(len(self.contexts), 2)
        with self.assertRaises(ValueError):
            self.bridge.decide(text, (0, 0))

    def test_bounded_short_thinking_and_raw_mode(self):
        class Unfinished(RecordingNative):
            def forward(self, *, tokens):
                result = super().forward(tokens=tokens)
                result.argmax = lambda: ord("x")
                return result

        raw, short = RecordingNative(), Unfinished()
        raw_bridge = stage.FrozenBridge(lambda: raw, stage.Interface("raw-query"))
        short_bridge = stage.FrozenBridge(lambda: short, stage.Interface("native-short-think", 2))
        try:
            raw_bridge.encode("A")
            short_bridge.encode("A")
            self.assertNotIn(stage.MARKERS["<|im_start|>"], raw.forward_calls[0])
            self.assertEqual(short.forward_calls[1:3], [[ord("x")]] * 2)
            self.assertEqual(short.forward_calls[3][0], stage.MARKERS["</think>"])
            self.assertEqual(len(short.forward_calls), 4)
        finally:
            raw_bridge.reset()
            short_bridge.reset()

    def test_stateless_uses_public_horizon_in_question_and_cache_key(self):
        sentence = "The collected fragments look alike."
        self.bridge.action_probs_at(sentence, (0, 1, 2), 2)
        self.bridge.action_probs_at(sentence, (0, 1, 2), 1)
        self.bridge.action_probs_at(sentence, (0, 1, 2), 1)
        self.bridge.action_probs_at(sentence, (0, 1), 2)
        prompts = [s for s in self.contexts[0].inputs if s.startswith("user\n")]
        self.assertEqual(len(prompts), 3)
        self.assertIn("Two decision slots remain", prompts[0])
        self.assertIn("One decision slot remains", prompts[1])
        self.assertIn("only decision", prompts[2])
        self.assertNotIn("slots", prompts[2])
        self.assertEqual(self.bridge.action_cache_hits, 1)
        with self.assertRaisesRegex(ValueError, "horizon"):
            self.bridge.action_probs_at(sentence, (0, 1, 2), 3)

    def test_invalid_vocab_fails_closed(self):
        native = RecordingNative()
        native.vocab_size = 128
        with self.assertRaisesRegex(ValueError, "control token"):
            stage.FrozenBridge(lambda: native).encode("A")
        self.assertTrue(native.closed)

    def test_context_limit_rejects_before_any_forward(self):
        native = RecordingNative()
        native.ctx = 64
        bridge = stage.FrozenBridge(lambda: native, stage.Interface("native-short-think", 64))
        try:
            with self.assertRaisesRegex(ValueError, "context"):
                bridge.encode("Scene")
            self.assertEqual(native.forward_calls, [])
            self.assertEqual(native.tokens, [])
        finally:
            bridge.reset()


class GateTests(unittest.TestCase):
    def test_default_and_conflicting_flags_refuse_before_access(self):
        for flags in ([], ["--smoke", "--authorize-gpu"]):
            with self.subTest(flags=flags), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as e:
                stage.main(flags)
            self.assertEqual(e.exception.code, 2)

    def test_track5a_choice_requires_both_models_and_matching_source(self):
        with TemporaryDirectory(dir=stage.HERE) as temp, patch.object(stage, "TRACK5A", Path(temp)):
            root = Path(temp)
            source, path = root / "conclusions.md", root / "r5b_interface.json"
            modes, info = stage.read_interfaces()
            self.assertEqual(info["selection"], "preregistered-default")
            self.assertEqual(modes["4b"], stage.Interface())
            with self.assertRaises(FileNotFoundError):
                stage.read_interfaces(path)
            source.write_text("Decision on independent tasks.", encoding="utf-8")
            data = {"schema": 1, "source": source.name, "source_sha256": stage.digest(source),
                    "models": {"2b": {"interface": "raw-query"},
                               "4b": {"interface": "native-short-think", "think_tokens": 32}}}
            path.write_text(json.dumps(data), encoding="utf-8")
            modes, info = stage.read_interfaces()
            self.assertEqual(modes["4b"].think_tokens, 32)
            self.assertEqual(info["evidence_sha256"], stage.digest(source))
            source.write_text("Changed after selection.", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed"):
                stage.read_interfaces()
            data["models"].pop("2b")
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "both model"):
                stage.read_interfaces()

    def test_lock_failure_precedes_gpu_import_and_output(self):
        def fail():
            raise ValueError("world lock changed")

        with TemporaryDirectory(dir=stage.HERE) as temp, patch.object(stage, "HERE", Path(temp)), \
             patch.dict(sys.modules, {"lock_protocol": SimpleNamespace(verify_lock=fail)}), \
             patch.object(stage, "_gpu_opener", side_effect=AssertionError), self.assertRaisesRegex(ValueError, "lock"):
            stage.main(["--authorize-gpu"])
            self.fail("expected lock check to abort")

    def test_smoke_runs_all_combinations_using_no_gpu_module(self):
        def run(arm, bridge, *, blocks, out_dir):
            if arm == "stateless":
                bridge.decide("One fresh statement.", (0, 1))
            else:
                bridge.encode("One fresh statement.")
            return {"arm": arm, "blocks": [{} for _ in range(blocks)], "summary": {}}

        verify = Mock(return_value={"protocol_sha256": "test"})
        with TemporaryDirectory(dir=stage.HERE) as temp, patch.object(stage, "HERE", Path(temp)), \
             patch.object(stage, "TRACK5A", Path(temp) / "absent"), redirect_stdout(StringIO()), \
             patch.dict(sys.modules, {"lock_protocol": SimpleNamespace(verify_lock=verify),
                                      "experiment": SimpleNamespace(run_arm=run)}), \
             patch.object(stage, "_gpu_opener", side_effect=AssertionError):
            self.assertEqual(stage.main(["--smoke"]), 0)
            reports = list(Path(temp).rglob("run.json"))
            self.assertEqual(len(reports), 1)
            info = json.loads(reports[0].read_bytes())
            self.assertEqual((info["execution"], info["status"]), ("stage2_cpu_smoke", "complete"))
            self.assertEqual([(a["model"], a["arm"]) for a in info["completed"]],
                             [(m, a) for m in stage.MODELS for a in stage.ARMS])
            self.assertEqual(verify.call_count, 2)
            self.assertEqual(len(list(Path(temp).rglob("arm_result.json"))), 6)


if __name__ == "__main__":
    unittest.main()
