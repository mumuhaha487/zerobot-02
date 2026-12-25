"""Unit tests for first-spike recurrent current readout probe."""
from __future__ import annotations

import re
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
R14 = ROOT.parent
for _p in (str(ROOT), str(R14 / "isolated_life_v1"), str(R14 / "island_relation_pilot"), str(R14 / "snn_reentry")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_current_probe as rcp


class TestCurrentProbe(unittest.TestCase):
    def test_current_key_no_inflation_and_exact_norm_match(self):
        w = np.zeros((64, 64), dtype=np.float64)
        w[1, 0] = 0.05
        w[2, 0] = -0.05
        spk = np.zeros(64, dtype=bool)
        spk[0] = True
        k, raw_n = rcp.recurrent_current_key(w, spk, max_norm=1.0)
        self.assertAlmostEqual(raw_n, float(np.sqrt(0.05**2 + 0.05**2)), places=12)
        self.assertAlmostEqual(float(np.linalg.norm(k)), raw_n, places=12)  # NOT inflated to 1.0!

        # Zero spike -> exact zero current
        kz, rz = rcp.recurrent_current_key(w, np.zeros(64, dtype=bool), max_norm=1.0)
        self.assertEqual(rz, 0.0)
        self.assertEqual(float(np.linalg.norm(kz)), 0.0)

        # Match norm never inflates zero target or zero source
        v_nz = np.array([3.0, 4.0])
        self.assertEqual(float(np.linalg.norm(rcp.match_norm_without_inflation(np.zeros(2), 0.5))), 0.0)
        self.assertEqual(float(np.linalg.norm(rcp.match_norm_without_inflation(v_nz, 0.0))), 0.0)
        self.assertAlmostEqual(float(np.linalg.norm(rcp.match_norm_without_inflation(v_nz, 0.2))), 0.2, places=12)

    def test_sparse_dot_diff_properties(self):
        lp_a = np.log(np.array([0.7, 0.2, 0.1]))
        lp_b = np.log(np.array([0.2, 0.7, 0.1]))
        qa = np.array([1.0, 0.0, 0.0])
        qb = np.array([0.0, 1.0, 0.0])
        self.assertEqual(rcp.sparse_dot_diff(lp_a, lp_a, qa, qb), 0.0)
        self.assertGreater(rcp.sparse_dot_diff(lp_a, lp_b, qa, qb), 0.0)
        self.assertLess(rcp.sparse_dot_diff(lp_b, lp_a, qa, qb), 0.0)

    def test_blind_pack_irregular_unique_ids_no_order_leak(self):
        recs = [
            {"pair_idx": i // 2, "side": "A" if i % 2 == 0 else "B", "arm": "curr_own_W",
             "decode_seed": 100 + i, "event_step": 10 + i,
             "prior_text": f"p{i}", "later_text": f"l{i}", "later_status": "called_nonempty", "later_finish_reason": "length"}
            for i in range(16)
        ]
        pack1, key1 = rcp.build_irregular_blind_pack(recs)
        pack2, _key2 = rcp.build_irregular_blind_pack(recs)
        ids1 = [x["id"] for x in pack1]
        self.assertEqual(len(set(ids1)), 16)
        self.assertNotEqual([x["prior_text"] for x in pack1], [x["prior_text"] for x in pack2])
        for row in pack1:
            self.assertEqual(set(row.keys()), {"id", "prior_text", "later_text", "later_status", "later_finish_reason"})
        self.assertEqual(len(key1["items"]), 16)

    def test_fresh_dir_guard_and_hygiene(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "nonempty"
            d.mkdir()
            (d / "x").write_text("1", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                rcp.main(["--out-dir", str(d)])

        forbidden = [
            re.compile("ZB02-" + r"R14-\d{8}"),
            re.compile("ZB02-" + r"COMM-\d{8}"),
            re.compile(r"\.local_" + r"r14_runtime"),
            re.compile("island2_dev_cuda_" + r"\d{8}"),
            re.compile("D:" + r"[/\\]project", re.IGNORECASE),
            re.compile("C:" + r"[/\\]Users", re.IGNORECASE),
        ]
        for p in ROOT.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in (".py", ".md", ".json", ".txt"):
                continue
            txt = p.read_text(encoding="utf-8")
            for pat in forbidden:
                self.assertIsNone(pat.search(txt), f"forbidden pattern {pat.pattern} in {p.relative_to(ROOT)}")


if __name__ == "__main__":
    unittest.main()
