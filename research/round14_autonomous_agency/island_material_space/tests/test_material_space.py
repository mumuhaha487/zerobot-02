"""CPU unit tests for island_material_space (fixture, RFC-7396 strict validator, occlusion, crash-restart, hygiene)."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from fixture_demo import run_fixture_suite  # type: ignore
from perception import render_open_perception  # type: ignore
from world import (  # type: ignore
    MaterialWorldStore,
    occluded_columns,
    split_visible_occluded,
    validate_and_plan_patch,
)


class TestMaterialSpace(unittest.TestCase):
    def test_fixture_suite_all_checks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = run_fixture_suite(Path(td) / "fix_db")
            self.assertTrue(res["all_checks_ok"], f"fixture failed: {res['checks']}")

    def test_strict_validator_edge_cases(self) -> None:
        cur = {"s1": {"x": 1, "y": 1, "shape": "block", "material": "stone"}}
        # Bool as int rejected
        p_bool = validate_and_plan_patch(
            json.dumps({"base_version": 1, "objects": {"n1": {"x": True, "y": 0, "shape": "rod", "material": "iron"}}}),
            finish_reason="stop", current_objects=cur, current_version=1, material_remaining=10,
        )
        self.assertFalse(p_bool["accepted"])
        # Coordinate collision rejected
        p_col = validate_and_plan_patch(
            json.dumps({"base_version": 1, "objects": {"n1": {"x": 1, "y": 1, "shape": "rod", "material": "iron"}}}),
            finish_reason="stop", current_objects=cur, current_version=1, material_remaining=10,
        )
        self.assertFalse(p_col["accepted"])
        self.assertIn("position_occupied", p_col["reason"])
        # Unknown object field (e.g. note/message echo channel) rejected
        p_note = validate_and_plan_patch(
            json.dumps({"base_version": 1, "objects": {"s1": {"note": "hello"}}}),
            finish_reason="stop", current_objects=cur, current_version=1, material_remaining=10,
        )
        self.assertFalse(p_note["accepted"])
        self.assertIn("unknown_object_fields", p_note["reason"])
        # Delete non-existent key is zero-cost noop
        p_noop_del = validate_and_plan_patch(
            json.dumps({"base_version": 1, "objects": {"missing": None}}),
            finish_reason="stop", current_objects=cur, current_version=1, material_remaining=10,
        )
        self.assertFalse(p_noop_del["accepted"])
        self.assertEqual(p_noop_del["status"], "called_noop_patch")
        self.assertEqual(p_noop_del["cost"], 0)
        # Max object limit (12) enforced
        full = {f"o{i}": {"x": i % 6, "y": i // 6, "shape": "block", "material": "clay"} for i in range(12)}
        p_lim = validate_and_plan_patch(
            json.dumps({"base_version": 1, "objects": {"extra": {"x": 0, "y": 5, "shape": "rod", "material": "wood"}}}),
            finish_reason="stop", current_objects=full, current_version=1, material_remaining=10,
        )
        self.assertFalse(p_lim["accepted"])
        self.assertIn("object_limit_exceeded", p_lim["reason"])

    def test_open_perception_has_no_instructions_or_self_pronoun(self) -> None:
        vis, _occ = split_visible_occluded(
            {"s1": {"x": 1, "y": 1, "shape": "block", "material": "stone"}, "s2": {"x": 4, "y": 2, "shape": "rod", "material": "wood"}},
            tick=1,
        )
        self.assertEqual(list(occluded_columns(1)), [1, 2])
        self.assertNotIn("s1", vis)
        self.assertIn("s2", vis)
        txt = render_open_perception(tick=1, world_version=3, material_remaining=16, visible_objects=vis)
        for bad in ("我", "请", "任务", "目标", "选择", "例子", "？", "?", "允许", "可以", "回复"):
            self.assertNotIn(bad, txt)

    def test_empty_site_and_snn_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "empty_w"
            st = MaterialWorldStore(home)
            arr = {"w": np.arange(4, dtype=np.float64)}
            st.init_new(
                run_id="empty_test", backend_kind="fixture", is_formal=False,
                identity={"k": 1}, config={"c": 1}, initial_objects={},
                snn_arrays=arr, assoc_arrays=arr, rng_state={"s": 1},
            )
            st.close()
            st2 = MaterialWorldStore(home)
            st2.acquire_lock()
            st2.open_db()
            try:
                loaded = st2.load_state()
                self.assertEqual(loaded["objects"], {})
                np.testing.assert_array_equal(loaded["snn_arrays"]["w"], arr["w"])
            finally:
                st2.close()

    def test_program_level_stub_run_9b_batch_and_counterfactual(self) -> None:
        import run_material_9b as rm  # type: ignore
        import scene_memory as sm  # type: ignore

        class _FakeBackend:
            hidden_size = 16
            identity_info = {"kind": "stub"}

            def __init__(self) -> None:
                self._n = 0

            def perceive_text(self, text: str, *, on_token_hidden, max_tokens: int = 256):
                ids = [3, 4, 5]
                for i in range(len(ids)):
                    on_token_hidden(np.full(16, 0.5 + 0.1 * i, dtype=np.float64), i)
                return {"token_ids": ids, "dtype": "float16", "tokens_fed": len(ids)}

        fake_b = _FakeBackend()
        orig_gen = rm.generate_from_novel_prefix_hooked
        orig_yib = rm.YiBaseBackend

        def _fake_gen(backend, prefix_text, **kw):
            fake_b._n += 1
            if fake_b._n == 5:  # first open call emits one valid RFC-7396 create!
                txt = json.dumps({"base_version": 1, "objects": {"c1": {"x": 3, "y": 3, "shape": "disc", "material": "clay"}}})
                fin = "stop"
            else:
                txt = "路边有一块石头。"
                fin = "stop"
            return {
                "status": "called_nonempty",
                "input_token_ids": [1, 2],
                "output_token_ids": [10, 11],
                "output_text": txt,
                "finish_reason": fin,
                "decode_seed": kw["decode_seed"],
                "hook": {"mod_hook_calls": 1, "dtype": "torch.bfloat16", "alpha": 0.05, "effective_delta_norm": 1.0, "changed_values": 10},
            }

        rm.YiBaseBackend = lambda *a, **kw: fake_b
        rm.generate_from_novel_prefix_hooked = _fake_gen
        try:
            with tempfile.TemporaryDirectory() as td:
                out_dir = Path(td) / "batch_out"
                res = rm.run_9b_batch(Path(td), out_dir, device="cpu", max_windows=2)
                self.assertEqual(res["positive_instructed"]["total_probes"], 4)
                self.assertEqual(res["open_9b"]["windows_run"], 2)
                self.assertEqual(res["open_9b"]["total_material_spent"], 2)
                self.assertIsNotNone(res["open_9b"]["counterfactuals"])
                self.assertEqual(set(res["open_9b"]["counterfactuals"]["branches"].keys()), {"real_consequence", "cost_only_revoked", "same_cost_unrelated"})
        finally:
            rm.YiBaseBackend = orig_yib
            rm.generate_from_novel_prefix_hooked = orig_gen

    def test_public_source_hygiene(self) -> None:
        bad_patterns = [r"D:\\project", r"C:\\Users", r"\.local_r14_runtime", r"/content/", r"ZB02-", r"zerobot-r14-"]
        for p in HERE.rglob("*"):
            if not p.is_file() or p.suffix not in (".py", ".md") or p.name == Path(__file__).name:
                continue
            txt = p.read_text(encoding="utf-8")
            for pat in bad_patterns:
                self.assertIsNone(re.search(pat, txt), f"hygiene match {pat} in {p.name}")


if __name__ == "__main__":
    unittest.main()
