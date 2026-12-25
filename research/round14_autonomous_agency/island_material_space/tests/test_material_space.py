"""CPU unit & cross-process tests for island_material_space (schema v2, in-context writeback, resume, counterfactuals, hygiene)."""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(HERE), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _stub_worker import STUB_BACKEND_KIND, STUB_LAYER_INDEX, TinyFakeBackend  # type: ignore
from fixture_demo import run_fixture_suite  # type: ignore
from perception import render_open_perception  # type: ignore
import run_material_9b as rm  # type: ignore
from scene_memory import compute_single_step_fused, make_shared_context  # type: ignore
from world import (  # type: ignore
    LINEAGE_MAINLINE,
    MaterialWorldStore,
    RNG_POLICY_DERIVED,
    SCHEMA_VERSION,
    build_same_cost_unrelated_world,
    occluded_columns,
    read_world_status_readonly,
    sha256_file_bytes,
    split_visible_occluded,
    validate_and_plan_patch,
)


def _dump_db(db_path: Path) -> dict:
    con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        meta = {r["key"]: r["value_text"] for r in con.execute("SELECT key, value_text FROM meta WHERE value_text IS NOT NULL").fetchall()}
        objs = [dict(r) for r in con.execute("SELECT obj_key, x, y, shape, material FROM objects ORDER BY obj_key").fetchall()]
        ledger = [dict(r) for r in con.execute("SELECT tick_at, delta, reason, balance_after FROM call_ledger ORDER BY seq").fetchall()]
        ticks = [
            dict(r)
            for r in con.execute(
                "SELECT tick_before, tick_after, version_before, version_after, status, reason, "
                "trigger_source, perception_text, world_before_json, world_after_json, raw_output_text, "
                "input_token_ids_json, output_token_ids_json, finish_reason, material_before, material_after, "
                "material_spent, call_budget_before, call_budget_after, ops_json, meta_json "
                "FROM ticks ORDER BY seq"
            ).fetchall()
        ]
        interventions = [dict(r) for r in con.execute("SELECT at_tick, branch, reason, before_json, after_json FROM interventions ORDER BY seq").fetchall()]
        blobs = {r["key"]: r["value_blob"] for r in con.execute("SELECT key, value_blob FROM meta WHERE value_blob IS NOT NULL").fetchall()}
    finally:
        con.close()
    return {"meta": meta, "objs": objs, "ledger": ledger, "ticks": ticks, "interventions": interventions, "blobs": blobs}


def _unpack_blob(blob: bytes) -> dict[str, np.ndarray]:
    import io
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def _make_legacy_v1_db(home: Path) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    db = home / "world.sqlite3"
    con = sqlite3.connect(str(db))
    con.executescript(
        """
        CREATE TABLE meta (key TEXT PRIMARY KEY, value_text TEXT, value_blob BLOB);
        CREATE TABLE objects (obj_key TEXT PRIMARY KEY, x INTEGER, y INTEGER, shape TEXT, material TEXT, created_tick INTEGER, updated_tick INTEGER, origin TEXT);
        CREATE TABLE call_ledger (seq INTEGER PRIMARY KEY AUTOINCREMENT, utc TEXT, tick_at INTEGER, delta INTEGER, reason TEXT, balance_after INTEGER);
        CREATE TABLE ticks (seq INTEGER PRIMARY KEY AUTOINCREMENT, utc TEXT, tick_before INTEGER, tick_after INTEGER, version_before INTEGER, version_after INTEGER, status TEXT, reason TEXT, trigger_source TEXT, perception_text TEXT, visible_json TEXT, occluded_json TEXT, world_before_json TEXT, world_after_json TEXT, raw_output_text TEXT, input_token_ids_json TEXT, output_token_ids_json TEXT, finish_reason TEXT, material_before INTEGER, material_after INTEGER, material_spent INTEGER, call_budget_before INTEGER, call_budget_after INTEGER, ops_json TEXT, meta_json TEXT);
        INSERT INTO meta VALUES ('schema_version', '1', NULL);
        INSERT INTO meta VALUES ('run_id', 'legacy_v1', NULL);
        INSERT INTO meta VALUES ('backend_kind', 'dev_yi15_9b_base_nf4_non_formal', NULL);
        INSERT INTO meta VALUES ('is_formal', '0', NULL);
        INSERT INTO meta VALUES ('tick', '0', NULL);
        INSERT INTO meta VALUES ('world_version', '1', NULL);
        INSERT INTO meta VALUES ('material_initial', '16', NULL);
        INSERT INTO meta VALUES ('material_remaining', '16', NULL);
        INSERT INTO meta VALUES ('call_budget_initial', '12', NULL);
        INSERT INTO meta VALUES ('call_budget_remaining', '12', NULL);
        INSERT INTO meta VALUES ('next_decode_seq', '0', NULL);
        INSERT INTO meta VALUES ('call_in_flight', '0', NULL);
        INSERT INTO meta VALUES ('failure_halted', '0', NULL);
        INSERT INTO call_ledger(utc, tick_at, delta, reason, balance_after) VALUES ('2026-01-01T00:00:00Z', 0, 12, 'initial_call_budget', 12);
        """
    )
    con.commit()
    con.close()
    return db


class TestMaterialSpace(unittest.TestCase):
    def test_fixture_suite_all_checks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = run_fixture_suite(Path(td) / "fix_db")
            self.assertTrue(res["all_checks_ok"], f"fixture failed: {res['checks']}")

    def test_strict_validator_edge_cases(self) -> None:
        cur = {"s1": {"x": 1, "y": 1, "shape": "block", "material": "stone"}}
        p_bool = validate_and_plan_patch(
            json.dumps({"base_version": 1, "objects": {"n1": {"x": True, "y": 0, "shape": "rod", "material": "iron"}}}),
            finish_reason="stop", current_objects=cur, current_version=1, material_remaining=10,
        )
        self.assertFalse(p_bool["accepted"])
        p_col = validate_and_plan_patch(
            json.dumps({"base_version": 1, "objects": {"n1": {"x": 1, "y": 1, "shape": "rod", "material": "iron"}}}),
            finish_reason="stop", current_objects=cur, current_version=1, material_remaining=10,
        )
        self.assertFalse(p_col["accepted"])
        self.assertIn("position_occupied", p_col["reason"])
        p_note = validate_and_plan_patch(
            json.dumps({"base_version": 1, "objects": {"s1": {"note": "hello"}}}),
            finish_reason="stop", current_objects=cur, current_version=1, material_remaining=10,
        )
        self.assertFalse(p_note["accepted"])
        self.assertIn("unknown_object_fields", p_note["reason"])
        p_noop_del = validate_and_plan_patch(
            json.dumps({"base_version": 1, "objects": {"missing": None}}),
            finish_reason="stop", current_objects=cur, current_version=1, material_remaining=10,
        )
        self.assertFalse(p_noop_del["accepted"])
        self.assertEqual(p_noop_del["status"], "called_noop_patch")
        self.assertEqual(p_noop_del["cost"], 0)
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
                snn_arrays=arr, assoc_arrays=arr, rng_state={"policy": RNG_POLICY_DERIVED, "evolved_rng_stream_persisted": False},
            )
            st.close()
            st2 = MaterialWorldStore(home)
            loaded = st2.open_for_resume(
                expected_backend_kind="fixture", expected_is_formal=False,
                expected_identity={"k": 1}, expected_config={"c": 1},
            )
            try:
                self.assertEqual(loaded["schema_version"], SCHEMA_VERSION)
                self.assertEqual(loaded["objects"], {})
                np.testing.assert_array_equal(loaded["snn_arrays"]["w"], arr["w"])
            finally:
                st2.close()

    def test_in_context_writeback_tiny_torch_model(self) -> None:
        # 1) Length truncation (3 non-stop tokens, NO EOS): first AND last token forwarded in-context!
        b = TinyFakeBackend()
        b.model.scripted_ids = [17, 18, 19, 17]
        v_read = np.linspace(-1.0, 1.0, b.hidden_size, dtype=np.float64)
        got: list[tuple[np.ndarray, int, int]] = []
        prefix = "场地：测试"
        p_ids = b.tokenize_raw(prefix)
        res = rm.generate_hooked_with_writeback(
            b, prefix, max_new_tokens=3, decode_seed=42, temperature=0.8, top_p=0.9, repetition_penalty=1.0,
            v_read=v_read, nbar=2.0, on_gen_hidden=lambda h, i, t: got.append((h.copy(), i, t)),
        )
        self.assertEqual(res["finish_reason"], "length")
        self.assertEqual(res["output_token_ids"], [17, 18, 19])
        self.assertEqual(res["writeback_token_ids"], [17, 18, 19])
        self.assertEqual(res["writeback_source"], "in_context_generation_hook")
        self.assertFalse(res["writeback_real_gpu_verified"])
        self.assertEqual([t for _, _, t in got], [17, 18, 19])
        self.assertEqual([i for _, i, _ in got], [0, 1, 2])
        self.assertEqual(res["hook"]["mod_hook_calls"], 1)
        self.assertEqual(len(b.perceive_calls), 0)
        # Verify forward trace: 1 prefill + 3 single-token decode forwards (incl. last token!).
        self.assertEqual(len(b.model.forward_trace), 4)
        self.assertTrue(b.model.forward_trace[0]["is_prefill"])
        self.assertEqual([tr["input_ids"] for tr in b.model.forward_trace[1:]], [[17], [18], [19]])
        # Verify prefill hook math matches numpy reference.
        with b.torch.inference_mode():
            base_h = b.model.embed(b.torch.tensor([[p_ids[-1]]], dtype=b.torch.long))
            base_h = b.model.layers[1](b.model.layers[0](base_h, len(p_ids) - 1), len(p_ids) - 1)[0, -1, :].numpy()
        _fused, ref_stats = compute_single_step_fused(base_h, v_read, 2.0)
        self.assertAlmostEqual(res["hook"]["alpha"], ref_stats["alpha"], places=5)
        self.assertAlmostEqual(res["hook"]["effective_delta_norm"], ref_stats["effective_delta_norm"], places=4)
        # Verify captured in-context hidden for token 0 differs from standalone re-tokenization at pos 0.
        standalone_h0: list[np.ndarray] = []
        b.perceive_text(res["output_text"], on_token_hidden=lambda h, _p: standalone_h0.append(h.copy()))
        self.assertFalse(np.allclose(got[0][0], standalone_h0[0]))

        # 2) max_new_tokens=1 non-stop: 1 decode forward, written back once!
        b2 = TinyFakeBackend()
        b2.model.scripted_ids = [17, 18]
        got2: list[int] = []
        res2 = rm.generate_hooked_with_writeback(
            b2, prefix, max_new_tokens=1, decode_seed=43, temperature=0.8, top_p=0.9, repetition_penalty=1.0,
            v_read=None, nbar=0.0, on_gen_hidden=lambda _h, _i, t: got2.append(t),
        )
        self.assertEqual(res2["finish_reason"], "length")
        self.assertEqual(res2["output_token_ids"], [17])
        self.assertEqual(got2, [17])
        self.assertEqual(res2["hook"]["mod_hook_calls"], 0)
        self.assertEqual(len(b2.model.forward_trace), 2)

        # 3) EOS stop mid-way: stop token NOT forwarded and NOT written back.
        b3 = TinyFakeBackend()
        b3.model.scripted_ids = [17, 18, 2]
        got3: list[int] = []
        res3 = rm.generate_hooked_with_writeback(
            b3, prefix, max_new_tokens=5, decode_seed=44, temperature=0.8, top_p=0.9, repetition_penalty=1.0,
            v_read=None, nbar=0.0, on_gen_hidden=lambda _h, _i, t: got3.append(t),
        )
        self.assertEqual(res3["finish_reason"], "stop")
        self.assertEqual(res3["output_token_ids"], [17, 18])
        self.assertEqual(got3, [17, 18])
        self.assertEqual(len(b3.model.forward_trace), 3)

        # 4) Direct end (stop on step 0): 0 decode forwards, 0 writebacks.
        b4 = TinyFakeBackend()
        b4.model.scripted_ids = [2]
        got4: list[int] = []
        res4 = rm.generate_hooked_with_writeback(
            b4, prefix, max_new_tokens=5, decode_seed=45, temperature=0.8, top_p=0.9, repetition_penalty=1.0,
            v_read=None, nbar=0.0, on_gen_hidden=lambda _h, _i, t: got4.append(t),
        )
        self.assertEqual(res4["status"], "called_direct_end")
        self.assertEqual(res4["finish_reason"], "stop")
        self.assertEqual(got4, [])
        self.assertEqual(len(b4.model.forward_trace), 1)

    def test_pre_deduct_guards_and_lock_ownership(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "guard_db"
            st = MaterialWorldStore(home)
            st.init_new(
                run_id="guard", backend_kind="fixture", is_formal=False,
                identity={"k": 1}, config={"c": 1}, initial_call_budget=12,
            )
            try:
                # Wrong tick_at / wrong next_decode_seq rejected.
                with self.assertRaisesRegex(RuntimeError, "tick_mismatch"):
                    st.pre_deduct_call(tick_at=1, next_decode_seq=1)
                with self.assertRaisesRegex(RuntimeError, "decode_seq_mismatch"):
                    st.pre_deduct_call(tick_at=0, next_decode_seq=2)
                # First valid pre_deduct: 12 -> 11.
                self.assertEqual(st.pre_deduct_call(tick_at=0, next_decode_seq=1), (12, 11))
                # Repeat exact call (the old 12->11->10 bug!) MUST fail.
                with self.assertRaisesRegex(RuntimeError, "call_already_in_flight"):
                    st.pre_deduct_call(tick_at=0, next_decode_seq=1)
                with self.assertRaisesRegex(RuntimeError, "call_already_in_flight"):
                    st.pre_deduct_call(tick_at=0, next_decode_seq=2)
                cur = st.load_state()
                self.assertEqual(cur["call_budget_remaining"], 11)
                self.assertEqual(cur["call_budget_ledger_sum"], 11)
                self.assertEqual(cur["next_decode_seq"], 1)
                # Contending store failing lock + close MUST NOT delete st's lock.
                contender = MaterialWorldStore(home)
                with self.assertRaises(RuntimeError):
                    contender.acquire_lock()
                contender.close()
                self.assertTrue(st.lock_path.exists())
                # Non-call commit while in_flight MUST fail.
                with self.assertRaisesRegex(RuntimeError, "non_call_commit_while_in_flight"):
                    st.commit_tick_step(
                        tick_before=0, tick_after=1, version_before=1, version_after=1,
                        status="no_spike_no_call", reason="x", trigger_source="x", perception_text="x",
                        visible_objs={}, occluded_objs={}, world_before=cur["objects"], world_after=cur["objects"],
                        raw_output_text=None, input_token_ids=[], output_token_ids=[], finish_reason="not_called",
                        material_before=16, material_after=16, material_spent=0,
                        call_budget_before=11, call_budget_after=11, ops=[], meta_extra={},
                        snn_arrays=None, assoc_arrays=None, rng_state=None,
                        clear_in_flight=False, is_call_commit=False, halt=False,
                    )
            finally:
                st.close()
            self.assertFalse(st.lock_path.exists())

    def test_cross_process_resume_matches_continuous_and_counterfactuals(self) -> None:
        worker = str(TESTS_DIR / "_stub_worker.py")
        with tempfile.TemporaryDirectory() as td:
            cont_dir = Path(td) / "continuous"
            split_root = Path(td) / "split"
            split_open = split_root / "open_9b"

            # 1) Continuous 5-tick run (ticks 0..4) with counterfactuals.
            p_cont = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", worker, "init", "--home", str(cont_dir), "--windows", "5", "--run-cf", "--cf-windows", "4"],
                capture_output=True, text=True, encoding="utf-8", check=True,
            )
            # Default stdout MUST NOT print private output text!
            for private_tok in ("私有见闻", "c1", "base_version"):
                self.assertNotIn(private_tok, p_cont.stdout)

            # 2) Split across 3 distinct OS processes with varying transient load_elapsed_sec telemetry!
            p1 = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", worker, "init", "--home", str(split_root), "--windows", "1", "--load-sec", "0.11"],
                capture_output=True, text=True, encoding="utf-8", check=True,
            )
            p2 = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", worker, "resume", "--home", str(split_open), "--windows", "2", "--load-sec", "0.73"],
                capture_output=True, text=True, encoding="utf-8", check=True,
            )
            p3 = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", worker, "resume", "--home", str(split_open), "--windows", "2", "--load-sec", "1.42", "--run-cf", "--cf-windows", "4"],
                capture_output=True, text=True, encoding="utf-8", check=True,
            )
            for proc in (p1, p2, p3):
                for private_tok in ("私有见闻", "c1", "base_version"):
                    self.assertNotIn(private_tok, proc.stdout)

            d_cont = _dump_db(cont_dir / "open_9b" / "world.sqlite3")
            d_split = _dump_db(split_open / "world.sqlite3")

            self.assertEqual(d_cont["objs"], d_split["objs"])
            self.assertEqual(d_cont["ledger"], d_split["ledger"])
            self.assertEqual(d_cont["ticks"], d_split["ticks"])
            self.assertEqual(d_cont["interventions"], [])
            self.assertEqual(d_split["interventions"], [])
            for mk in (
                "schema_version", "tick", "world_version", "material_remaining",
                "call_budget_remaining", "next_decode_seq", "rng_policy",
                "rng_state_json", "first_valid_mutation_seen", "first_valid_mutation_json",
                "first_valid_mutation_cut_file", "identity_sha256", "config_sha256",
            ):
                self.assertEqual(d_cont["meta"][mk], d_split["meta"][mk], f"mismatch on meta[{mk}]")
            # Confirm honest RNG policy label!
            rng_meta = json.loads(d_split["meta"]["rng_state_json"])
            self.assertEqual(rng_meta["policy"], RNG_POLICY_DERIVED)
            self.assertFalse(rng_meta["evolved_rng_stream_persisted"])
            # Confirm second valid mutation at tick 2 did NOT overwrite first mutation cut at tick 0!
            fvm = json.loads(d_split["meta"]["first_valid_mutation_json"])
            self.assertEqual(fvm["mutation_tick"], 0)
            self.assertEqual(fvm["changed_keys"], ["c1"])
            self.assertEqual(d_split["ticks"][2]["status"], "called_mutated_world")
            # Confirm bit-exact SNN and Assoc arrays across processes!
            for bkey in ("snn_arrays_blob", "assoc_arrays_blob"):
                a_cont = _unpack_blob(d_cont["blobs"][bkey])
                a_split = _unpack_blob(d_split["blobs"][bkey])
                self.assertEqual(set(a_cont.keys()), set(a_split.keys()))
                for k in a_cont:
                    np.testing.assert_array_equal(a_cont[k], a_split[k])

            # 3) Counterfactual triplet checks on split run!
            # Stub run_id must NOT pretend to be real Yi!
            self.assertNotIn("yi9b", d_split["meta"]["run_id"])
            self.assertIn(STUB_BACKEND_KIND, d_split["meta"]["run_id"])
            self.assertEqual(d_split["meta"]["lineage_role"], LINEAGE_MAINLINE)
            self.assertEqual(d_split["meta"]["is_formal"], "0")
            parent_run_id = d_split["meta"]["run_id"]
            parent_db_sha_before = sha256_file_bytes(split_open / "world.sqlite3")

            cf_root = split_open / "counterfactuals"
            d_real = _dump_db(cf_root / "real_consequence" / "world.sqlite3")
            d_rev = _dump_db(cf_root / "cost_only_revoked" / "world.sqlite3")
            d_unr = _dump_db(cf_root / "same_cost_unrelated" / "world.sqlite3")

            # Distinct internal lineage identity persisted in SQLite for ALL 3 branches!
            for bname, dbd in (
                ("real_consequence", d_real),
                ("cost_only_revoked", d_rev),
                ("same_cost_unrelated", d_unr),
            ):
                self.assertEqual(dbd["meta"]["lineage_role"], f"counterfactual_{bname}")
                self.assertEqual(dbd["meta"]["parent_run_id"], parent_run_id)
                self.assertEqual(dbd["meta"]["branch_id"], bname)
                self.assertTrue(dbd["meta"]["branch_origin"].startswith("counterfactual_fork_tick0_cut1"))
                self.assertNotEqual(dbd["meta"]["run_id"], parent_run_id)
                self.assertEqual(dbd["meta"]["is_formal"], "0")
                # Copy/rename branch to a completely neutral path; MUST STILL be rejected by status,
                # open_for_resume, resume_open_9b_column, AND CLI resume-open!
                copied = Path(td) / f"disguised_main_{bname}"
                copied.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cf_root / bname / "world.sqlite3", copied / "world.sqlite3")
                ro_cf = read_world_status_readonly(copied)
                self.assertFalse(ro_cf["resumable"])
                self.assertIn(f"counterfactual_{bname}", ro_cf["resume_block_reason"])
                self.assertEqual(ro_cf["parent_run_id"], parent_run_id)
                self.assertEqual(ro_cf["branch_id"], bname)
                copied_sha_before = sha256_file_bytes(copied / "world.sqlite3")
                p_rej = subprocess.run(
                    [sys.executable, "-B", "-X", "utf8", str(TESTS_DIR / "_stub_worker.py"), "resume", "--home", str(copied), "--windows", "1"],
                    capture_output=True, text=True, encoding="utf-8",
                )
                self.assertNotEqual(p_rej.returncode, 0)
                self.assertEqual(sha256_file_bytes(copied / "world.sqlite3"), copied_sha_before)
                self.assertFalse((copied / "world.lock").exists())
                cli_rej = subprocess.run(
                    [sys.executable, "-B", "-X", "utf8", str(HERE / "cli.py"), "resume-open", "--home", str(copied), "--model-dir", td, "--add-windows", "1"],
                    capture_output=True, text=True, encoding="utf-8",
                )
                self.assertNotEqual(cli_rej.returncode, 0)
                self.assertEqual(sha256_file_bytes(copied / "world.sqlite3"), copied_sha_before)
                self.assertFalse((copied / "world.lock").exists())

            # Parent mainline DB remained 100% unchanged!
            self.assertEqual(sha256_file_bytes(split_open / "world.sqlite3"), parent_db_sha_before)

            # real_consequence MUST reproduce mainline step-for-step with ZERO interventions!
            self.assertEqual(d_real["interventions"], [])
            self.assertEqual(d_real["ticks"], d_split["ticks"])
            self.assertEqual(d_real["ledger"], d_split["ledger"])
            self.assertEqual(d_real["objs"], d_split["objs"])
            for bkey in ("snn_arrays_blob", "assoc_arrays_blob"):
                a_r = _unpack_blob(d_real["blobs"][bkey])
                a_m = _unpack_blob(d_split["blobs"][bkey])
                for k in a_r:
                    np.testing.assert_array_equal(a_r[k], a_m[k])

            # cost_only_revoked preserves tick-0 history & ledger, logs external intervention separately,
            # and tick 1 perceives W0 (without c1)!
            self.assertEqual(len(d_rev["interventions"]), 1)
            self.assertEqual(d_rev["ticks"][0], d_split["ticks"][0])
            self.assertEqual(d_rev["ledger"][:2], d_split["ledger"][:2])
            self.assertNotIn('"c1"', d_rev["ticks"][1]["perception_text"])
            self.assertEqual(d_rev["ticks"][1]["raw_output_text"], "私有见闻_仅初物")
            self.assertEqual(json.loads(d_rev["ticks"][1]["meta_json"])["decode_seed"], json.loads(d_split["ticks"][1]["meta_json"])["decode_seed"])

            # same_cost_unrelated preserves tick-0 history & ledger, introduces disjoint u1 at exact cost 2,
            # and tick 1 sees u1 (NOT c1)!
            self.assertEqual(len(d_unr["interventions"]), 1)
            self.assertEqual(d_unr["ticks"][0], d_split["ticks"][0])
            self.assertEqual(d_unr["ledger"][:2], d_split["ledger"][:2])
            self.assertNotIn('"c1"', d_unr["ticks"][1]["perception_text"])
            self.assertIn('"u1"', d_unr["ticks"][1]["perception_text"])
            self.assertEqual(d_unr["ticks"][1]["raw_output_text"], "私有见闻_见无关物")
            # Cut file hash matches manifest.
            cut_manifest = json.loads((split_open / "first_mutation_cut.json").read_text(encoding="utf-8"))
            self.assertEqual(sha256_file_bytes(split_open / cut_manifest["cut_file"]), cut_manifest["cut_sha256"])

            # Also test unstamped lineage_role DB & mainline-with-intervention DB rejected as mainline!
            unstamped = Path(td) / "unstamped_main"
            unstamped.mkdir(parents=True, exist_ok=True)
            shutil.copy2(split_open / "world.sqlite3", unstamped / "world.sqlite3")
            con_u = sqlite3.connect(str(unstamped / "world.sqlite3"))
            con_u.execute("DELETE FROM meta WHERE key='lineage_role'")
            con_u.commit()
            con_u.close()
            self.assertFalse(read_world_status_readonly(unstamped)["resumable"])
            self.assertEqual(read_world_status_readonly(unstamped)["resume_block_reason"], "missing_lineage_role")
            p_un = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", str(TESTS_DIR / "_stub_worker.py"), "resume", "--home", str(unstamped), "--windows", "1"],
                capture_output=True, text=True, encoding="utf-8",
            )
            self.assertNotEqual(p_un.returncode, 0)

            polluted = Path(td) / "polluted_interventions_main"
            polluted.mkdir(parents=True, exist_ok=True)
            shutil.copy2(split_open / "world.sqlite3", polluted / "world.sqlite3")
            con_p = sqlite3.connect(str(polluted / "world.sqlite3"))
            con_p.execute("INSERT INTO interventions(utc, at_tick, branch, reason, before_json, after_json, details_json) VALUES('2026-01-01T00:00:00Z', 5, 'cost_only_revoked', 'manual', '{}', '{}', '{}')")
            con_p.commit()
            con_p.close()
            self.assertFalse(read_world_status_readonly(polluted)["resumable"])
            self.assertEqual(read_world_status_readonly(polluted)["resume_block_reason"], "interventions_present")
            p_pol = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", str(TESTS_DIR / "_stub_worker.py"), "resume", "--home", str(polluted), "--windows", "1"],
                capture_output=True, text=True, encoding="utf-8",
            )
            self.assertNotEqual(p_pol.returncode, 0)

    def test_full_perception_over_256_tokens_and_truncation_rejection(self) -> None:
        # Construct the exact 9-visible-object tick=8 site (s1, s2 + k0..k6 in cols 0/1; occluded=[2,3]).
        nine_objs = {
            "s1": {"x": 1, "y": 1, "shape": "block", "material": "stone"},
            "s2": {"x": 4, "y": 2, "shape": "rod", "material": "wood"},
            "k0": {"x": 0, "y": 0, "shape": "disc", "material": "clay"},
            "k1": {"x": 0, "y": 1, "shape": "ring", "material": "iron"},
            "k2": {"x": 0, "y": 2, "shape": "sheet", "material": "cloth"},
            "k3": {"x": 0, "y": 3, "shape": "wedge", "material": "glass"},
            "k4": {"x": 1, "y": 0, "shape": "block", "material": "wood"},
            "k5": {"x": 1, "y": 2, "shape": "rod", "material": "stone"},
            "k6": {"x": 1, "y": 3, "shape": "disc", "material": "iron"},
        }
        vis8, occ8 = split_visible_occluded(nine_objs, 8)
        self.assertEqual(len(vis8), 9)
        self.assertEqual(len(occ8), 0)
        perc8 = render_open_perception(tick=8, world_version=8, material_remaining=2, visible_objects=vis8)

        class _LongTokBackend(TinyFakeBackend):
            def __init__(self, *, silent_trunc_cap: int | None = None, mismatch_gen: bool = False) -> None:
                super().__init__(mode="no_action")
                self._silent_trunc_cap = silent_trunc_cap
                self._mismatch_gen = mismatch_gen
                self._tok_calls = 0

            def tokenize_raw(self, text: str) -> list[int]:
                self._tok_calls += 1
                if text in self._tok_to_id:
                    return [self._tok_to_id[text]]
                # Deterministic byte-ish encoding guaranteeing >256 tokens for 9-object tick=8 site!
                ids = [1] + [10 + (b % 60) for b in text.encode("utf-8")]
                if self._mismatch_gen and self._tok_calls >= 3:
                    return ids[:-1]
                return ids

            def perceive_text(self, text: str, *, on_token_hidden, max_tokens: int = 256):
                ids = self.tokenize_raw(text)
                cap = min(max_tokens, self._silent_trunc_cap) if self._silent_trunc_cap is not None else max_tokens
                ids = ids[:cap]
                captured: list[np.ndarray] = []

                def _cap(_m, _i, out):
                    h = out[0] if isinstance(out, tuple) else out
                    captured.append(h[0, :, :].detach().to(self.torch.float64).cpu().numpy())
                    return out

                handle = self.layers[self.layer_index].register_forward_hook(_cap)
                try:
                    with self.torch.inference_mode():
                        self.model.scripted_ids = self._select_script(text)
                        inp = self.torch.tensor([ids], dtype=self.torch.long, device=self.device)
                        out = self.model(input_ids=inp, use_cache=False)
                        dtype_str = str(out.logits.dtype)
                finally:
                    handle.remove()
                h_seq = captured[0]
                for pos in range(len(ids)):
                    on_token_hidden(h_seq[pos], pos)
                self.model.scripted_ids = self._select_script(text)
                return {"token_ids": ids, "dtype": dtype_str, "tokens_fed": len(ids)}

        def _init_tick8_store(home: Path, backend: _LongTokBackend, *, max_perc: int) -> tuple[MaterialWorldStore, object, object, dict]:
            proto, maps = make_shared_context(backend.hidden_size)
            from scene_memory import CenteredDeltaState, PlasticSNN  # type: ignore

            snn0 = PlasticSNN(proto.snn, proto.seeds.snn_init)
            assoc0 = CenteredDeltaState.zeros(proto.snn.n_neurons, backend.hidden_size)
            cfg = rm.build_immutable_config(
                proto, maps, max_perception_tokens=max_perc, layer_index=STUB_LAYER_INDEX
            )
            st = MaterialWorldStore(home)
            st.init_new(
                run_id="long_perc_test",
                backend_kind=STUB_BACKEND_KIND,
                is_formal=False,
                identity=backend.identity_info,
                config=cfg,
                protocol_sha256=proto.config_sha256,
                shared_maps_sha256=maps.digest,
                initial_objects=nine_objs,
                snn_arrays=snn0.state_arrays(),
                assoc_arrays=rm._assoc_to_arrays(assoc0),
                rng_state=rm.make_seed_schedule_state(
                    decode_seed_base=rm.SEED_OPEN_DECODE_BASE,
                    noise_seed_base=rm.SEED_OPEN_NOISE_BASE,
                    snn_init_seed=int(proto.seeds.snn_init),
                ),
            )
            # Move store cleanly to tick=8 via sqlite meta so render_open_perception renders tick=8 with all 9 visible!
            st.conn.execute("UPDATE meta SET value_text='8' WHERE key='tick'")
            st.conn.execute("UPDATE meta SET value_text='8' WHERE key='world_version'")
            st.conn.execute("UPDATE meta SET value_text='2' WHERE key='material_remaining'")
            return st, proto, maps, cfg

        with tempfile.TemporaryDirectory() as td:
            # A) Full perception > 256 tokens succeeds with exact parity between SNN and generation!
            b_full = _LongTokBackend()
            full_len = len(b_full.tokenize_raw(perc8))
            self.assertGreater(full_len, 256)
            st_a, proto_a, maps_a, cfg_a = _init_tick8_store(Path(td) / "full_ok", b_full, max_perc=1024)
            try:
                self.assertEqual(cfg_a["max_perception_tokens"], 1024)
                self.assertTrue(cfg_a["require_exact_prefix_match"])
                r_a = rm._step_open_world_once(
                    st_a, b_full, proto_a, maps_a,
                    decode_seed_base=rm.SEED_OPEN_DECODE_BASE,
                    noise_seed_base=rm.SEED_OPEN_NOISE_BASE,
                    max_perception_tokens=1024,
                )
                self.assertEqual(r_a["status"], "called_private_prose_only")
                self.assertEqual(r_a["perception_tokens"], full_len)
                d_a = _dump_db(Path(td) / "full_ok" / "world.sqlite3")
                self.assertEqual(len(json.loads(d_a["ticks"][0]["input_token_ids_json"])), full_len)
                self.assertTrue(json.loads(d_a["ticks"][0]["meta_json"])["perception_prefix_exact_match"])
            finally:
                st_a.close()

            # B) Silently truncating backend (caps at 256) -> caught, halted, NO call deducted, unpolluted SNN/assoc!
            b_tr = _LongTokBackend(silent_trunc_cap=256)
            st_b, proto_b, maps_b, _cfg_b = _init_tick8_store(Path(td) / "silent_trunc", b_tr, max_perc=1024)
            try:
                pre_b = st_b.load_state()
                r_b = rm._step_open_world_once(
                    st_b, b_tr, proto_b, maps_b,
                    decode_seed_base=rm.SEED_OPEN_DECODE_BASE,
                    noise_seed_base=rm.SEED_OPEN_NOISE_BASE,
                    max_perception_tokens=1024,
                )
                self.assertEqual(r_b["status"], "perception_failed_halted")
                self.assertIn("perception_truncated_or_mismatch", r_b["reason"])
                post_b = st_b.load_state()
                self.assertTrue(post_b["failure_halted"])
                self.assertEqual(post_b["call_budget_remaining"], pre_b["call_budget_remaining"])
                self.assertEqual(post_b["next_decode_seq"], pre_b["next_decode_seq"])
                for k in pre_b["snn_arrays"]:
                    np.testing.assert_array_equal(post_b["snn_arrays"][k], pre_b["snn_arrays"][k])
                self.assertEqual(int(post_b["assoc_arrays"]["episodes_written"][0]), 0)
            finally:
                st_b.close()

            # C) Input exceeds max_perception_tokens=256 -> explicitly halts before perception (NOT silent drop or no_spike)!
            b_cap = _LongTokBackend()
            st_c, proto_c, maps_c, _cfg_c = _init_tick8_store(Path(td) / "over_cap", b_cap, max_perc=256)
            try:
                pre_c = st_c.load_state()
                r_c = rm._step_open_world_once(
                    st_c, b_cap, proto_c, maps_c,
                    decode_seed_base=rm.SEED_OPEN_DECODE_BASE,
                    noise_seed_base=rm.SEED_OPEN_NOISE_BASE,
                    max_perception_tokens=256,
                )
                self.assertEqual(r_c["status"], "perception_failed_halted")
                self.assertIn("perception_token_limit_exceeded", r_c["reason"])
                post_c = st_c.load_state()
                self.assertTrue(post_c["failure_halted"])
                self.assertEqual(post_c["call_budget_remaining"], pre_c["call_budget_remaining"])
                self.assertEqual(int(post_c["assoc_arrays"]["episodes_written"][0]), 0)
            finally:
                st_c.close()

            # D) Prefix mismatch between perception and generation -> caught & halted as called_failed!
            b_mm = _LongTokBackend(mismatch_gen=True)
            st_d, proto_d, maps_d, _cfg_d = _init_tick8_store(Path(td) / "prefix_mm", b_mm, max_perc=1024)
            try:
                r_d = rm._step_open_world_once(
                    st_d, b_mm, proto_d, maps_d,
                    decode_seed_base=rm.SEED_OPEN_DECODE_BASE,
                    noise_seed_base=rm.SEED_OPEN_NOISE_BASE,
                    max_perception_tokens=1024,
                )
                self.assertEqual(r_d["status"], "called_failed")
                self.assertIn("generation_prefix_mismatch", r_d["reason"])
                post_d = st_d.load_state()
                self.assertTrue(post_d["failure_halted"])
                self.assertEqual(post_d["call_budget_remaining"], 11)
            finally:
                st_d.close()

    def test_same_cost_unrelated_invariants_and_unavailable(self) -> None:
        w0 = {"s1": {"x": 1, "y": 1, "shape": "block", "material": "stone"}, "s2": {"x": 4, "y": 2, "shape": "rod", "material": "wood"}}
        # Create cost 2 with u1 already occupied in w0 -> skips u1, picks u2!
        w0_u1 = {**w0, "u1": {"x": 2, "y": 2, "shape": "disc", "material": "iron"}}
        wa_c = {**w0_u1, "c1": {"x": 3, "y": 3, "shape": "disc", "material": "clay"}}
        p1 = build_same_cost_unrelated_world(world_before=w0_u1, world_real_after=wa_c, real_changed_keys=["c1"], target_cost=2)
        self.assertTrue(p1["available"])
        self.assertEqual(p1["cost"], 2)
        self.assertIn("u2", p1["objects"])
        self.assertEqual(p1["objects"]["u1"], w0_u1["u1"])  # never overwrites existing key!
        self.assertNotIn("c1", p1["objects"])

        # Modify cost 1 with two objects -> modifies s2 (disjoint from s1)!
        wa_m = {**w0, "s1": {**w0["s1"], "shape": "ring"}}
        p2 = build_same_cost_unrelated_world(world_before=w0, world_real_after=wa_m, real_changed_keys=["s1"], target_cost=1)
        self.assertTrue(p2["available"])
        self.assertEqual(p2["cost"], 1)
        self.assertEqual(p2["touched_keys"], ["s2"])
        self.assertEqual(p2["objects"]["s1"], w0["s1"])

        # Single object in w0 modified or deleted at cost 1 -> MUST report unavailable!
        w_one = {"s1": {"x": 1, "y": 1, "shape": "block", "material": "stone"}}
        p_unav_mod = build_same_cost_unrelated_world(
            world_before=w_one, world_real_after={"s1": {**w_one["s1"], "shape": "ring"}}, real_changed_keys=["s1"], target_cost=1
        )
        self.assertFalse(p_unav_mod["available"])
        p_unav_del = build_same_cost_unrelated_world(
            world_before=w_one, world_real_after={}, real_changed_keys=["s1"], target_cost=1
        )
        self.assertFalse(p_unav_del["available"])

        # Compound cost 3 (create + delete) -> creates u1 + modifies s2!
        wa_3 = {"s2": w0["s2"], "c1": {"x": 3, "y": 3, "shape": "disc", "material": "clay"}}
        p3 = build_same_cost_unrelated_world(world_before=w0, world_real_after=wa_3, real_changed_keys=["s1", "c1"], target_cost=3)
        self.assertTrue(p3["available"])
        self.assertEqual(p3["cost"], 3)
        self.assertTrue(set(p3["touched_keys"]).isdisjoint({"s1", "c1"}))

    def test_resume_rejections_v1_mid_call_failure_no_action_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1) Legacy v1 DB: readonly status works (resumable=False); resume & pre_deduct & CLI fail!
            v1_home = Path(td) / "legacy_v1"
            _make_legacy_v1_db(v1_home)
            ro_v1 = read_world_status_readonly(v1_home)
            self.assertEqual(ro_v1["schema_version"], 1)
            self.assertFalse(ro_v1["resumable"])
            self.assertEqual(ro_v1["resume_block_reason"], "legacy_schema_v1")
            s_v1 = MaterialWorldStore(v1_home)
            with self.assertRaises(RuntimeError):
                s_v1.open_for_resume(
                    expected_backend_kind="dev_yi15_9b_base_nf4_non_formal", expected_is_formal=False,
                    expected_identity={"k": 1}, expected_config={"c": 1},
                )
            self.assertFalse((v1_home / "world.lock").exists())
            cli = str(HERE / "cli.py")
            c_res_v1 = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", cli, "resume-open", "--home", str(v1_home), "--model-dir", td, "--add-windows", "1"],
                capture_output=True, text=True, encoding="utf-8",
            )
            self.assertNotEqual(c_res_v1.returncode, 0)
            self.assertFalse((v1_home / "world.lock").exists())

            # 2) Valid v2 stub run: verify rejection on wrong weights, wrong config, wrong protocol, wrong backend, locked dir.
            b = TinyFakeBackend(weight_sha="sha_A", mode="no_action")
            proto, maps = make_shared_context(b.hidden_size)
            no_act_root = Path(td) / "no_act"
            res_na = rm.run_open_9b_column(
                b, proto, maps, no_act_root, max_windows=2, backend_kind=STUB_BACKEND_KIND,
                is_formal=False, layer_index=STUB_LAYER_INDEX, run_counterfactuals=True,
            )
            self.assertIsNone(res_na["counterfactuals"])
            self.assertFalse((no_act_root / "open_9b" / "counterfactuals").exists())
            open_na = no_act_root / "open_9b"
            good_cfg = rm.build_immutable_config(proto, maps, layer_index=STUB_LAYER_INDEX)

            with self.assertRaises(RuntimeError):
                MaterialWorldStore(open_na).open_for_resume(
                    expected_backend_kind=STUB_BACKEND_KIND, expected_is_formal=False,
                    expected_identity=TinyFakeBackend(weight_sha="sha_B").identity_info,
                    expected_config=good_cfg, expected_protocol_sha256=proto.config_sha256,
                    expected_shared_maps_sha256=maps.digest,
                )
            with self.assertRaises(RuntimeError):
                MaterialWorldStore(open_na).open_for_resume(
                    expected_backend_kind=STUB_BACKEND_KIND, expected_is_formal=False,
                    expected_identity=b.identity_info,
                    expected_config={**good_cfg, "decode_seed_base": 12345},
                    expected_protocol_sha256=proto.config_sha256,
                    expected_shared_maps_sha256=maps.digest,
                )
            with self.assertRaises(RuntimeError):
                MaterialWorldStore(open_na).open_for_resume(
                    expected_backend_kind="other_backend", expected_is_formal=False,
                    expected_identity=b.identity_info, expected_config=good_cfg,
                    expected_protocol_sha256=proto.config_sha256,
                    expected_shared_maps_sha256=maps.digest,
                )
            with self.assertRaises(RuntimeError):
                MaterialWorldStore(open_na).open_for_resume(
                    expected_backend_kind=STUB_BACKEND_KIND, expected_is_formal=False,
                    expected_identity=b.identity_info, expected_config=good_cfg,
                    expected_protocol_sha256="wrong_proto", expected_shared_maps_sha256=maps.digest,
                )
            # Missing dir MUST NOT silently create a DB.
            missing_dir = Path(td) / "does_not_exist"
            with self.assertRaises(FileNotFoundError):
                MaterialWorldStore(missing_dir).open_for_resume(
                    expected_backend_kind=STUB_BACKEND_KIND, expected_is_formal=False,
                    expected_identity=b.identity_info, expected_config=good_cfg,
                    expected_protocol_sha256=proto.config_sha256, expected_shared_maps_sha256=maps.digest,
                )
            self.assertFalse(missing_dir.exists())

            # 3) Mid-call generation failure preserves deducted budget, halts store, does NOT pollute assoc/SNN.
            bf = TinyFakeBackend(mode="fail_mid_call")
            fail_root = Path(td) / "fail_mid"
            res_f = rm.run_open_9b_column(
                bf, proto, maps, fail_root, max_windows=2, backend_kind=STUB_BACKEND_KIND,
                is_formal=False, layer_index=STUB_LAYER_INDEX,
            )
            self.assertEqual(res_f["windows_run"], 1)
            self.assertEqual(res_f["call_budget_remaining_end"], 11)
            self.assertEqual(res_f["next_decode_seq_end"], 1)
            self.assertTrue(res_f["failure_halted_end"])
            self.assertFalse(res_f["call_in_flight_end"])
            d_fail = _dump_db(fail_root / "open_9b" / "world.sqlite3")
            assoc_fail = _unpack_blob(d_fail["blobs"]["assoc_arrays_blob"])
            # Only the 1 perception episode wrote into assoc; partial generated token 0 did NOT pollute it!
            self.assertEqual(int(assoc_fail["episodes_written"][0]), 1)
            with self.assertRaisesRegex(RuntimeError, "停呼"):
                MaterialWorldStore(fail_root / "open_9b").open_for_resume(
                    expected_backend_kind=STUB_BACKEND_KIND, expected_is_formal=False,
                    expected_identity=bf.identity_info, expected_config=good_cfg,
                    expected_protocol_sha256=proto.config_sha256, expected_shared_maps_sha256=maps.digest,
                )

            # 4) CLI surface check: no test-injection flags, invalid window counts rejected.
            c_help = subprocess.run([sys.executable, "-B", "-X", "utf8", cli, "resume-open", "--help"], capture_output=True, text=True, encoding="utf-8", check=True)
            for forbidden in ("override", "fake", "stub", "seed-override"):
                self.assertNotIn(forbidden, c_help.stdout.lower())
            c_bad_w = subprocess.run([sys.executable, "-B", "-X", "utf8", cli, "resume-open", "--home", str(open_na), "--model-dir", td, "--add-windows", "0"], capture_output=True, text=True, encoding="utf-8")
            self.assertNotEqual(c_bad_w.returncode, 0)
            c_bad_m = subprocess.run([sys.executable, "-B", "-X", "utf8", cli, "run-9b-batch", "--model-dir", td, "--out-dir", str(Path(td) / "x"), "--max-windows", "0"], capture_output=True, text=True, encoding="utf-8")
            self.assertNotEqual(c_bad_m.returncode, 0)

    def test_public_source_hygiene(self) -> None:
        bad_patterns = [r"D:\\project", r"C:\\Users", r"\.local_r14_runtime", r"/content/", r"ZB02-", r"zerobot-r14-"]
        for p in HERE.rglob("*"):
            if not p.is_file() or p.suffix not in (".py", ".md") or p.name == Path(__file__).name:
                continue
            txt = p.read_text(encoding="utf-8")
            for pat in bad_patterns:
                self.assertIsNone(re.search(pat, txt), f"hygiene match {pat} in {p.name}")
        # Verify production runner removed re-tokenization writeback and override_patch hook.
        prod_src = (HERE / "run_material_9b.py").read_text(encoding="utf-8")
        self.assertNotIn("override_patch", prod_src)
        self.assertNotIn("SEED_CF_", prod_src)
        self.assertNotIn("perceive_text(raw_out", prod_src)


if __name__ == "__main__":
    unittest.main()
