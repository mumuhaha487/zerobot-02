"""CPU-only tests using a randomly initialized real Qwen3, without downloads."""

import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

import bridge
from bridge import ARMS, BridgeModel


class BridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(981)
        config = Qwen3Config(
            vocab_size=71, hidden_size=32, num_hidden_layers=8, intermediate_size=48,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            max_position_embeddings=64, attention_dropout=0.0, pad_token_id=0,
        )
        config._attn_implementation = "sdpa"
        self.lm = Qwen3ForCausalLM(config).eval()
        self.ids = torch.tensor([[4, 6, 7, 2, 0], [0, 4, 6, 7, 2]])
        self.mask = self.ids.ne(0).long()
        self.body = torch.tensor([[0.2, 0.8, 0.1, 0.9], [0.8, 0.2, 0.9, 0.1]])

    def test_common_head_freeze_and_physical_slot_count(self):
        head = BridgeModel(self.lm, "none", 1).readout.state_dict()
        sizes = []
        handle = self.lm.model.layers[0].register_forward_pre_hook(
            lambda _, args: sizes.append(args[0].shape[1])
        )
        try:
            for seed, arm in enumerate(ARMS):
                model = BridgeModel(self.lm, arm, 4, seed=seed + 3).eval()
                for key, value in model.readout.state_dict().items():
                    self.assertTrue(torch.equal(value, head[key]))
                self.assertTrue(all(not p.requires_grad for p in self.lm.parameters()))
                self.assertEqual(model(self.ids, self.mask, self.body).shape, (2, 2))
                self.assertEqual(sizes[-1], 5 + (4 if arm in ("m1", "fixed") else 0))
                self.assertEqual(model.mid_layers, (2, 4, 6) if arm == "m2" else ())
                self.assertTrue(all(k.startswith(("bridge.", "readout.")) for k in model.small_state_dict()))
        finally:
            handle.remove()

    def test_only_dynamic_bridges_change_with_body(self):
        neutral = torch.full_like(self.body, 0.5)
        models = {a: BridgeModel(self.lm, a, 4, seed=8).eval() for a in ARMS}
        with torch.no_grad():
            for arm, model in models.items():
                first = model.native_logits(self.ids, self.mask, self.body)
                second = model.native_logits(self.ids, self.mask, self.body.flip(0))
                self.assertEqual(torch.equal(first, second), arm not in ("m1", "m2"))
                self.assertEqual(first.shape, (2, 5, 71))
                last = model.native_last_logits(self.ids, self.mask, self.body)
                torch.testing.assert_close(last, first[[0, 1], [3, 4]], rtol=1e-5, atol=1e-6)
            self.assertTrue(torch.equal(models["m1"].encode(self.ids, self.mask, neutral),
                                        models["fixed"].encode(self.ids, self.mask)))
            with self.assertRaises(ValueError):
                models["m2"](self.ids, self.mask)

    def test_exact_neutral_native_logits_after_update(self):
        m2 = BridgeModel(self.lm, "m2", 4, seed=23)
        opt = torch.optim.AdamW([p for p in m2.parameters() if p.requires_grad], lr=0.002)
        F.cross_entropy(m2(self.ids, self.mask, self.body), torch.tensor([0, 1])).backward()
        opt.step()
        m2.eval()
        neutral = torch.full_like(self.body, 0.5)
        calls = []
        handles = [m.register_forward_hook(lambda _, __, y: calls.append(y.shape))
                   for m in m2.bridge.layers.values()]
        try:
            with torch.no_grad():
                self.assertEqual(m2.bridge.gate(torch.zeros_like(neutral)).count_nonzero(), 0)
                for mask in (None, self.mask, torch.ones_like(self.mask)):
                    raw = self.lm(self.ids, attention_mask=mask, use_cache=False).logits
                    actual = m2.native_logits(self.ids, mask, neutral)
                    self.assertTrue(torch.equal(raw, actual))
            self.assertEqual(len(calls), 9)
        finally:
            for handle in handles:
                handle.remove()

    def test_checkpoint_gradients_match_with_two_batches_in_flight(self):
        for arm in ("m1", "m2", "fixed"):
            with self.subTest(arm=arm):
                plain = BridgeModel(self.lm, arm, 4, seed=58, dropout=0.2, checkpointing=False)
                ckpt = BridgeModel(self.lm, arm, 4, seed=58, dropout=0.2, checkpointing=True)

                def gradients(model):
                    torch.manual_seed(123)
                    a = model(self.ids, self.mask, self.body)
                    b = model(self.ids.flip(0), self.mask.flip(0), self.body.flip(0))
                    loss = F.cross_entropy(a, torch.tensor([0, 1])) + F.cross_entropy(b, torch.tensor([0, 1]))
                    loss.backward()
                    return {k: p.grad for k, p in model.named_parameters() if p.requires_grad}

                expected = gradients(plain)
                with patch.object(bridge, "checkpoint", wraps=bridge.checkpoint) as spy:
                    actual = gradients(ckpt)
                    self.assertGreaterEqual(spy.call_count, 3 * 2)
                self.assertEqual(set(actual), set(expected))
                for key in expected:
                    torch.testing.assert_close(actual[key], expected[key], rtol=1e-5, atol=1e-7)
                    self.assertGreater(actual[key].abs().max().item(), 0, key)
                self.assertTrue(all(p.grad is None for p in self.lm.parameters()))

    def test_fp16_backbone_fp32_trainables_replay_and_restore(self):
        self.lm.half()
        ids = self.ids[:1]
        for arm in ("m1", "m2", "fixed"):
            with self.subTest(arm=arm):
                model = BridgeModel(self.lm, arm, 1, dropout=0.0, seed=333)
                body = torch.tensor([[0.0]])
                params = [p for p in model.parameters() if p.requires_grad]
                self.assertTrue(all(p.dtype == torch.float32 for p in params))
                loss = F.cross_entropy(model(ids, None, body), torch.tensor([1]))
                loss.backward()
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in params))
                opt = torch.optim.AdamW(params, lr=0.001)
                opt.step()
                model.eval()
                replay = BridgeModel(self.lm, arm, 1, seed=111, dropout=0.0).eval()
                state = model.small_state_dict()
                replay.load_small_state_dict(state)
                with torch.no_grad():
                    self.assertTrue(torch.equal(model(ids, None, body), replay(ids, None, body)))
                    if arm == "m2":
                        raw = self.lm(ids, use_cache=False).logits.float()
                        self.assertTrue(torch.equal(raw, replay.native_logits(ids, None, body + 0.5)))
                del state[next(iter(state))]
                with self.assertRaises(ValueError):
                    replay.load_small_state_dict(state)


if __name__ == "__main__":
    unittest.main()
