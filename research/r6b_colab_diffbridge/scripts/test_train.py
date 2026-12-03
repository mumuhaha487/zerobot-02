"""CPU integration checks; all rows and weights here are synthetic."""
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

import train


class Tokenizer:
    pad_token_id = 0

    def __call__(self, texts, **kwargs):
        return {"input_ids": [[1 + sum(word.encode()) % 62 for word in text.split()]
                              for text in texts]}


def synthetic(root, task, split):
    n = train.TASKS[task][1 if split == "train" else 2]
    worlds = 16 if split == "train" else 24
    rows = []
    for i in range(n):
        row = {"id": f"{task}.{split}.{i}", "block": f"{split}.{i % worlds}",
               "text": f"route {i % worlds} {'slow' if i % 3 == 0 else 'fast'}",
               "body": [float(i % 2)] if task == "T1" else [.25, (i % 3) / 4, .33, .65]}
        if split == "train":
            row["label"] = i % 2
        rows.append(row)
    path = root / f"{task}_{split}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
    return path


class TrainTest(unittest.TestCase):
    def test_full_lock_and_blind_prediction(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as tmp:
            root = Path(tmp)
            for task in train.TASKS:
                synthetic(root, task, "train")
            args = Namespace(data=root, out=root / "out", model="tiny", epochs=2, patience=1,
                             batch=32, lr=.001, dropout=.10, weight_decay=.05, device="cpu")
            cfg = Qwen3Config(vocab_size=64, hidden_size=16, intermediate_size=24,
                              num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
                              head_dim=8, use_cache=False)
            torch.manual_seed(477)
            backbone = Qwen3ForCausalLM(cfg).requires_grad_(False).eval()
            with self.assertRaises(FileNotFoundError):
                train.prediction(backbone, Tokenizer(), args, "synthetic")
            train.training(backbone, Tokenizer(), args, "synthetic")
            train.verify_lock(args.out)
            self.assertEqual(len(list((args.out / "weights").glob("*.pt"))), 30)
            for task in train.TASKS:
                synthetic(root, task, "public")
                selection = train.read_json(args.out / "logs" / f"{task}_selection.json")
                first, second = map(set, selection["validation_worlds"])
                self.assertEqual(len(first | second), 16)
                self.assertFalse(first & second)
            train.prediction(backbone, Tokenizer(), args, "synthetic")
            for task, arm, _, tag in train.tags():
                p = args.out / "predictions" / (tag + ".jsonl")
                rows = [json.loads(line) for line in p.read_text().splitlines()]
                self.assertEqual(len(rows), train.TASKS[task][2])
                self.assertTrue(all("label" not in r and r["pred"] in (0, 1) for r in rows))
                stats = train.read_json(args.out / "logs" / (tag + ".json"))
                self.assertEqual(stats["history"][0]["gradient_audit"]["backbone_grad_tensors"], 0)
                if arm in ("m1", "fixed", "none", "m2"):
                    self.assertTrue(all(r["kv_extra"] == (4 if arm in ("m1", "fixed") else 0)
                                        for r in rows))
            public = root / "T1_public.jsonl"
            with public.open("a", encoding="utf8") as stream:
                stream.write(json.dumps({"label": 0}) + "\n")
            with self.assertRaisesRegex(ValueError, "Unexpected fields"):
                train.load_rows(root, "T1", "public")
            weight = next((args.out / "weights").glob("*.pt"))
            with weight.open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(RuntimeError, "Locked artifact changed"):
                train.verify_lock(args.out)


if __name__ == "__main__":
    unittest.main()
