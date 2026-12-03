"""CPU adapter regression tests using only unrelated dummy strings."""

import unittest
from unittest.mock import patch

from eval_adapter import SmolCPUBackend, _GGUFBackend, load_gguf_backend


class ABIContractTest(unittest.TestCase):
    def test_fake_bridge_matches_published_abi(self):
        import numpy as np

        class InMemoryBridge:
            dim, vocab_size, ctx = 1, 13, 64

            def reset(self):
                self.total = 0

            def tokenize(self, s):
                return [2, 3] if s else []

            def detokenize(self, ids):
                return str(list(ids))

            def token_embeddings(self, ids):
                return np.array(ids, dtype="float32")[:, None]

            def forward(self, *, tokens=None, embd=None, return_hidden=False):
                self.total += int(np.sum(tokens if tokens is not None else embd))
                z = np.eye(self.vocab_size, dtype="float32")[self.total % self.vocab_size]
                return (z, np.array([self.total], dtype="float32")) if return_hidden else z

        bridge = InMemoryBridge()
        disabled = _GGUFBackend(bridge, [10], False)
        with self.assertRaises(NotImplementedError):
            disabled.extract_hidden_and_logits("paper", [[2]])
        b = _GGUFBackend(bridge, [10], True)
        f = b.extract_hidden_and_logits("paper", [[2]])
        self.assertTrue(b.supports_continuous_prefix)
        self.assertEqual((f.hidden[0], f.kv_tokens, f.prefix_slots), (7, 3, 1))
        t = b.generate_batch(["paper"], 12, return_hidden=True)[0]
        self.assertEqual((t.token_ids, t.hidden[0], t.kv_tokens), ((5, 10), 20, 4))
        zero = b.generate_batch(["paper"], 0, return_hidden=True)[0]
        self.assertEqual((zero.token_ids, zero.hidden[0]), ((), 5))


class CPUAdapterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = SmolCPUBackend()
        import numpy as np
        cls.np = np

    def close(self, a, b):
        self.np.testing.assert_allclose(a, b, atol=3e-4, rtol=2e-5)

    def test_readout_matches_model_and_batched_order(self):
        b = self.b
        texts = ["A blue pencil", "Seven pages in the notebook contain diagrams.", "Ink"]
        feats = b.extract_batch(texts, batch_size=2, return_logits=True)
        t = b.torch
        for text, feature in zip(texts, feats):
            ids = t.tensor(b._tokens([text]), dtype=t.long, device="cpu")
            with t.inference_mode():
                ref = b.model(input_ids=ids, output_hidden_states=True, use_cache=False)
            self.close(feature.hidden, ref.hidden_states[-1][0, -1].numpy())
            self.close(feature.logits, ref.logits[0, -1].numpy())
            self.assertEqual(feature.kv_tokens, ids.shape[1])
            self.assertEqual(feature.prefix_slots, 0)
        self.assertEqual(t.get_num_threads(), 4)
        self.assertTrue(all(not p.requires_grad and p.device.type == "cpu"
                            for p in b.model.parameters()))

    def test_prefix_equivalence_and_isolation(self):
        b = self.b
        t = b.torch
        text = "Sample graphic"
        ids = b._tokens([text])[0]
        with t.inference_mode():
            token_emb = b.model.get_input_embeddings()(t.tensor(ids, device="cpu")).clone()
        before = b.extract_hidden_and_logits(text)
        rows = b.extract_batch(["", text, text], [token_emb, token_emb, None], return_logits=True)
        self.close(rows[0].logits, before.logits)
        self.close(rows[2].logits, before.logits)
        self.assertEqual((rows[0].text_tokens, rows[0].prefix_slots), (0, len(ids)))
        self.assertEqual(rows[1].kv_tokens, 2 * len(ids))
        with t.inference_mode():
            ref = b.model(input_ids=t.tensor([ids + ids], device="cpu"), use_cache=False)
        self.close(rows[1].logits, ref.logits[0, -1].numpy())
        self.assertGreater(float(abs(rows[1].logits - before.logits).max()), .01)

    def test_generation_batch_equals_independent_greedy(self):
        b = self.b
        t = b.torch
        texts = ["A plain sheet of", "Two distinct colors in the painting:"]
        generated = b.generate_batch(texts, 3, return_hidden=True)
        for text, row in zip(texts, generated):
            ids = b._tokens([text])[0]
            tape = ids.copy()
            with t.inference_mode():
                for _ in range(3):
                    ref = b.model(input_ids=t.tensor([tape], device="cpu"), use_cache=False)
                    tape.append(int(ref.logits[0, -1].argmax()))
                    if tape[-1] == b.eos_id:
                        break
                ref = b.model.model(input_ids=t.tensor([tape], device="cpu"), use_cache=False)
            self.close(row.hidden, ref.last_hidden_state[0, -1].numpy())
            self.assertEqual(row.token_ids, tuple(tape[len(ids):]))
            self.assertEqual(row.kv_tokens, len(tape))
            self.assertEqual(row.generated_tokens, len(tape) - len(ids))
        # Force an early stop in one row while another row continues.
        self.assertNotEqual(generated[0].token_ids[0], generated[1].token_ids[0])
        with patch.object(b, "eos_id", generated[0].token_ids[0]):
            early = b.generate_batch(texts, 3, return_hidden=True)
            self.assertEqual(early[0].generated_tokens, 1)
            self.assertGreater(early[1].generated_tokens, 1)
            self.close(early[0].hidden, b.generate_batch([texts[0]], 1, return_hidden=True)[0].hidden)

    def test_budget_and_shapes(self):
        b = self.b
        text = "Graph paper"
        zero = b.generate_batch([text], 0, return_hidden=True)[0]
        self.assertEqual(zero.token_ids, ())
        self.close(zero.hidden, b.extract_batch([text])[0].hidden)
        for invalid in [-1, 17, 2.5]:
            with self.assertRaises(ValueError):
                b.generate_short_thought(text, invalid)
        with self.assertRaises(ValueError):
            b.extract_batch([text], continuous_prefixes=[])
        with self.assertRaises(ValueError):
            b.extract_hidden_and_logits(text, [[1.0]])
        with self.assertRaises(ValueError):
            b.extract_hidden_and_logits("")
        with self.assertRaises(PermissionError):
            load_gguf_backend()


if __name__ == "__main__":
    unittest.main()
