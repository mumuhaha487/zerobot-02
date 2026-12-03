import copy
from hashlib import sha256
from pathlib import Path
import sys
import tempfile
import unittest

LOCAL = Path(__file__).resolve().parent
sys.path.insert(0, str(LOCAL))
import audit
from worker import cold, json_bytes
from cpu_guard import limit_cpu
from run_stage2_gpu import FakeNative, Interface


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        limit_cpu()
        cls.source = audit.HERE / "results/stage2_cpu_smoke/20261203T062934961775Z"
        cls.main = audit.read(cls.source / "run.json")

    def test_snapshots_replay_direct_stateless_and_direction(self):
        batch, expected, _ = audit.model_inputs(self.source, self.main, "2b", 1)
        rows = cold(FakeNative(), Interface(), batch)
        result = audit.cold_comparison(rows, expected, batch)
        self.assertEqual((result["exact"], result["readings"]), (12, 12))
        for row in rows:
            for value in row["values"]:
                self.assertEqual(len(value["perception"]), 0 if row["arm"] == "stateless" else 5)
                self.assertEqual(value["probs"][2], 0)
        expected["stateless", 0, "B"]["cold_b_reject_rebuke"] += .125
        result = audit.cold_comparison(rows, expected, batch)
        self.assertEqual(result["exact"], 11)
        self.assertAlmostEqual(result["max_abs_diff"], .125)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit.cold_comparison([rows[0], *rows[:-1]], expected, batch)
        with self.assertRaisesRegex(ValueError, "wrong cold input"):
            invalid = copy.deepcopy(rows)
            invalid[0]["packet_sha256"] = "0"*64
            audit.cold_comparison(invalid, expected, batch)
        with self.assertRaisesRegex(ValueError, "canonical packet"):
            modified = copy.deepcopy(batch[-1])
            modified["packet"]["slow"] = [[[1], [1, 2, 3]]]
            cold(FakeNative(), Interface(), [modified])

    def test_wake_gap_and_full_state_whitelist(self):
        with tempfile.TemporaryDirectory(dir=LOCAL) as name:
            root = Path(name)
            folder = root / "2b" / "dual"
            folder.mkdir(parents=True)
            example = audit.read(self.source / "2b" / "dual" / "arm_result.json")
            for edit, error in ((lambda ck: ck.update(wake_s=1), "clock"),
                                (lambda ck: ck["packet"].update(transcript="seen"), "packet")):
                altered = copy.deepcopy(example)
                edit(altered["blocks"][0]["cold_checkpoints"]["A"])
                (folder / "arm_result.json").write_bytes(json_bytes(altered))
                altered.pop("execution")
                (folder / "blocks.json").write_bytes(json_bytes(altered))
                with self.assertRaisesRegex(ValueError, error):
                    audit.model_inputs(root, self.main, "2b", 1)

    def test_full_hash_detects_unchosen_logit_and_signed_zero(self):
        import numpy as np
        with tempfile.TemporaryDirectory(dir=LOCAL) as name:
            dirs = [Path(name) / role for role in ("first", "second")]
            records = [[], []]
            for run, directory in enumerate(dirs):
                directory.mkdir()
                for i, text in enumerate(audit.PROBES):
                    vector = np.array([5, 4, 3, 2, 1, 0], dtype="<f4")
                    if run and i in (0, 1):
                        vector[5] = .5 if i == 0 else -0.
                    blob = vector.tobytes()
                    (directory / f"probe-{i}.f32le").write_bytes(blob)
                    records[run].append({"observation": text, "candidate_token_ids": list(range(5)),
                                         "f32le_sha256": sha256(blob).hexdigest(), "vocab_size": 6,
                                         "candidate_logits": [5,4,3,2,1], "candidate_top": "A",
                                         "vocab_top_id": 0, "perception": [1,0,0,0,0],
                                         "forward_token_slices_sha256": "test"})
            result = audit.compare_probes(*records, dirs)
            self.assertEqual(result["full_hash_matches"], 3)
            self.assertEqual(result["max_abs_diff"], .5)
            self.assertEqual(result["rows"][0]["argmax_abs_diff_id"], 5)
            self.assertEqual(result["rows"][0]["candidate_max_abs_diff"], 0)
            self.assertFalse(result["rows"][1]["full_hash_equal"])
            self.assertEqual(result["rows"][1]["max_abs_diff"], 0)

    def test_backend_requires_real_device_all_layers_and_cuda_buffers(self):
        entry = audit.read(audit.SHARED / "manifest.json")["models"]["2b"]
        model = audit.SHARED / entry["path"]
        sample = f"""llama_model_load_from_file_impl: using device CUDA0 (NVIDIA GPU) (pci)
llama_model_loader: loaded meta data with 31 key-value pairs and 311 tensors from {model} (version GGUF V3)
load_tensors: offloaded 29/29 layers to GPU
load_tensors:        CUDA0 model buffer size =  1050.43 MiB
llama_context: n_ctx         = 768
llama_context: n_batch       = 512
llama_context: n_ubatch      = 128
llama_kv_cache:      CUDA0 KV buffer size =    84.00 MiB
llama_kv_cache: size =   84.00 MiB K (f16):   42.00 MiB, V (f16): 42.00 MiB
llama_context:      CUDA0 compute buffer size =    75.19 MiB
"""
        with tempfile.TemporaryDirectory(dir=LOCAL) as name:
            path = Path(name) / "test.log"
            for old, new, expected in (("29/29", "29/29", True), ("29/29", "28/29", False),
                                       ("CUDA0 KV", "CPU KV", False), ("using device CUDA0", "using device CPU", False)):
                path.write_text(sample.replace(old, new), encoding="utf-8")
                self.assertIs(audit.log_evidence(path, entry)["cuda_full_offload_and_config"], expected)


if __name__ == "__main__":
    unittest.main()
