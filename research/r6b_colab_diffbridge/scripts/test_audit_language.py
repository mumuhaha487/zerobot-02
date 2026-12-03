"""CPU checks for matched bilingual priors, conditional scoring and free decoding."""

import math
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from audit_language import (
    CORPORA, ROOT, audit_priors, curve, greedy, matched_tokens, phrase_score, read_corpora, scan,
)
from bridge import BridgeModel


class CharTokenizer:
    eos_token_id = 256

    def encode(self, text, **kwargs):
        return list(text.encode("utf-8"))

    def decode(self, ids, **kwargs):
        return bytes(i % 256 for i in ids).decode("utf-8", errors="replace")


class LanguageAuditTest(unittest.TestCase):
    def test_fixed_corpus(self):
        corpora = read_corpora(ROOT / "corpora")
        self.assertEqual(sum(len(rows) for doc in corpora.values() for rows in doc.values()), 40)
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            (Path(temp) / CORPORA["r2b"][0]).write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                read_corpora(Path(temp))

    def test_separate_targets_and_full_vocabulary_kl(self):
        p = torch.tensor([[0.5, 0.5], [0.2, 0.8]], dtype=torch.float64).log()
        q = torch.tensor([[0.25, 0.75], [0.9, 0.1]], dtype=torch.float64).log()
        rows = matched_tokens(p, q, torch.tensor([0, 1]))
        self.assertAlmostEqual(rows[0]["kl_nats"], (math.log(2) + math.log(2 / 3)) / 2)
        self.assertAlmostEqual(rows[1]["nll"], -math.log(0.1))
        self.assertEqual(rows[0]["unequal_logits"], 2)
        self.assertTrue(all(r["kl_nats"] == r["max_abs_logit_delta"] == 0
                            for r in matched_tokens(p, p, torch.tensor([0, 1]))))

    def test_teacher_forcing_starts_after_prefix(self):
        def native(ids, body):
            following = (ids + 1) % 7
            logits = torch.zeros(*ids.shape, 7, dtype=torch.float64)
            return logits.scatter_(2, following.unsqueeze(-1), 3.0)

        row = phrase_score(native, [1, 2], [3, 4, 5], None, "cpu")
        correct = 3 - math.log(math.exp(3) + 6)
        self.assertAlmostEqual(row["sum_logp"], 3 * correct)
        self.assertEqual(len(row["token_logp"]), 3)
        tokenizer = CharTokenizer()
        tokenizer.eos_token_id = 4
        continuation = greedy(lambda ids, body: native(ids, body)[:, -1], tokenizer, [1, 2], None, "cpu", 8)
        self.assertEqual(continuation["ids"], [3, 4])
        self.assertEqual(continuation["stop"], "eos")

    def test_curves_distinguish_flat_and_reversals(self):
        self.assertIsNone(curve([2, 2, 2])["spearman"])
        self.assertAlmostEqual(curve([1, 2, 3])["spearman"], 1)
        self.assertAlmostEqual(curve([1, 2, 1])["endpoint_to_total_variation"], 0)
        self.assertEqual(curve([3, 2, 2, 1])["n_down"], 2)

    @torch.inference_mode()
    def test_native_qwen_end_to_end(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        config = Qwen3Config(vocab_size=257, hidden_size=32, num_attention_heads=4,
                             num_key_value_heads=2, head_dim=8, intermediate_size=64,
                             num_hidden_layers=4, max_position_embeddings=512)
        lm = Qwen3ForCausalLM(config).eval()
        arms = {arm: BridgeModel(lm, arm, 4, seed=31, checkpointing=False).eval() for arm in ("m1", "m2")}
        tokenizer = CharTokenizer()
        neutral = torch.full((1, 4), 0.5)
        docs = {"fixture": {"en": ["a train"], "zh": ["记录"]}}
        priors = audit_priors(lm, arms, tokenizer, docs, neutral, "cpu")
        self.assertTrue(priors["mean_kl_pass_all"] and priors["m2_all_scored_logits_equal"])
        self.assertGreater(priors["summary"]["fixture"]["en"]["m1"]["kl_nats"], 0)
        result = scan(lm, arms["m2"], tokenizer, "cpu")
        self.assertEqual(len(result["points"]), 9)
        self.assertEqual(result["points"][4]["gates"], [0] * 4)
        self.assertEqual(result["points"][4]["phrases"], result["base_phrases"])
        self.assertEqual(result["greedy"]["0.5"], result["greedy"]["base"])
        self.assertGreater(result["phrase_curves"]["advance"]["total_variation"], 0)


if __name__ == "__main__":
    unittest.main()
