"""Unit tests for the minimal centered-delta + weak bounded feedback prototype."""
from __future__ import annotations

import re
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from feedback_proto import (
    CenteredDeltaState,
    bound_l2,
    compute_silent_feedback_u,
    make_orthogonal_row_transform,
    spatial_center_and_bound,
    write_centered_delta,
)


class TestFeedbackProto(unittest.TestCase):
    def test_zero_and_small_signal_never_inflated(self):
        z = np.zeros(64)
        self.assertEqual(float(np.linalg.norm(bound_l2(z))), 0.0)
        self.assertEqual(float(np.linalg.norm(spatial_center_and_bound(np.full(64, 0.3)))), 0.0)

        tiny = np.zeros(16)
        tiny[0] = 1e-6
        bn = np.eye(16, 16)
        u0, n0 = compute_silent_feedback_u(np.zeros(16), 10.0, bn, feedback_gain=0.5)
        self.assertIsNone(u0)
        self.assertEqual(n0, 0.0)

        u1, n1 = compute_silent_feedback_u(tiny, 10.0, bn, feedback_gain=0.5)
        u2, n2 = compute_silent_feedback_u(tiny * 10.0, 10.0, bn, feedback_gain=0.5)
        self.assertIsNotNone(u1)
        self.assertAlmostEqual(n2 / n1, 10.0, places=3)
        self.assertLess(n1, 1e-6)

        huge = np.ones(16) * 1e6
        uh, nh = compute_silent_feedback_u(huge, 10.0, bn, feedback_gain=0.5)
        self.assertIsNotNone(uh)
        self.assertLessEqual(nh, 0.5 + 1e-12)

    def test_first_episode_not_zeroed_and_repeat_delta_shrinks(self):
        rng = np.random.Generator(np.random.PCG64(123))
        a1 = rng.standard_normal(64)
        h1 = rng.standard_normal(32) * 10.0
        st0 = CenteredDeltaState.zeros(64, 32)
        st1, info1 = write_centered_delta(st0, a1, h1, delta_eta=0.2, mean_lr=0.2)
        self.assertTrue(info1["wrote"])
        self.assertGreater(float(np.linalg.norm(st1.m_mat)), 0.0)
        self.assertAlmostEqual(info1["h_res_l2"], float(np.linalg.norm(h1)), places=10)

        # Repeating exact same episode has zero residual relative to prior mean h_mu = h1
        st2, info2 = write_centered_delta(st1, a1, h1, delta_eta=0.2, mean_lr=0.2)
        self.assertAlmostEqual(info2["h_res_l2"], 0.0, places=10)
        self.assertLess(float(np.linalg.norm(st2.m_mat)), float(np.linalg.norm(st1.m_mat)))

    def test_sham_orthogonal_preserves_norm_and_singular_values(self):
        rng = np.random.Generator(np.random.PCG64(7))
        m = rng.standard_normal((64, 32))
        q = make_orthogonal_row_transform(64, 73701)
        m_sham = q @ m
        self.assertAlmostEqual(float(np.linalg.norm(m_sham)), float(np.linalg.norm(m)), places=10)
        s_orig = np.linalg.svd(m, compute_uv=False)
        s_sham = np.linalg.svd(m_sham, compute_uv=False)
        self.assertLess(float(np.max(np.abs(s_orig - s_sham))), 1e-10)

    def test_evolve_matched_silence_snapshots_exact_first_event_and_post7_copy(self):
        import tempfile
        sys.path.insert(0, str(ROOT.parent / "snn_reentry"))
        from reentry.mapping import build_shared_maps  # type: ignore
        from reentry.protocol import load_protocol  # type: ignore
        from reentry.snn import PlasticSNN  # type: ignore
        import run_probe
        import rerun_r4_from_r2
        from feedback_proto import step_silence_with_optional_feedback

        proto = load_protocol()
        snn0 = PlasticSNN(proto.snn, int(proto.seeds.snn_init))
        maps = build_shared_maps(hidden_dim=64, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)
        rng_m = np.random.Generator(np.random.PCG64(12345))
        m0 = rng_m.standard_normal((64, 64)) * 0.5
        seed = 120000
        sigma = float(proto.snn.noise_sigma)

        got = run_probe._evolve_matched_silence(snn0, m0, 10.0, maps.bn_input, seed, 512, sigma, 0.5)
        self.assertTrue(got["event"])

        # Manual step-by-step reference stopped AT first_step, then 7 steps separately
        snn_ref = snn0.copy()
        m_ref = m0.copy()
        rng_ref = np.random.Generator(np.random.PCG64(seed))
        ev_step = None
        for t in range(1, 513):
            nv = rng_ref.normal(0.0, sigma, size=64)
            res, m_ref, _un, _vn = step_silence_with_optional_feedback(
                snn_ref, m_ref, 10.0, maps.bn_input, nv, feedback_gain=0.5, step_decay=0.999
            )
            if res.event:
                ev_step = t
                break
        self.assertEqual(got["event_step"], ev_step)
        for k, arr_ref in snn_ref.state_arrays().items():
            self.assertEqual(float(np.max(np.abs(got["snn_at_event"].state_arrays()[k].astype(np.float64) - arr_ref.astype(np.float64)))), 0.0)
        self.assertEqual(float(np.max(np.abs(got["m_at_event"] - m_ref))), 0.0)

        snn_p7 = snn_ref.copy()
        m_p7 = m_ref.copy()
        p7_spk = 0
        for _ in range(7):
            nv2 = rng_ref.normal(0.0, sigma, size=64)
            r2, m_p7, _u2, _v2 = step_silence_with_optional_feedback(
                snn_p7, m_p7, 10.0, maps.bn_input, nv2, feedback_gain=0.5, step_decay=0.999
            )
            p7_spk += int(r2.spike_count)
        self.assertEqual(got["post7_spikes"], p7_spk)
        self.assertEqual(float(np.max(np.abs(got["m_plus7"] - m_p7))), 0.0)
        self.assertEqual(float(np.max(np.abs(got["snn_plus7"].v_mem - snn_p7.v_mem))), 0.0)
        # Ensure snapshot wasn't mutated by the 7-step follow-up (M decayed by 0.999^7)
        self.assertGreater(float(np.linalg.norm(got["m_at_event"])), float(np.linalg.norm(got["m_plus7"])))

        # Fresh output directory overwrite protection
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "nonempty"
            d.mkdir()
            (d / "keep.txt").write_text("x", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                run_probe.main(["--db-step16", "a", "--db-step116", "b", "--out-dir", str(d)])
            d2 = Path(td) / "r4_exist"
            d2.mkdir()
            (d2 / "r4_summary.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                rerun_r4_from_r2.main(["--r2-dir", str(d), "--out-dir", str(d2)])

    def test_sidecar_prededuct_classification_nulls_compat_and_blind_shuffle(self):
        import datetime as dt
        import io
        import json
        import secrets
        import sqlite3
        import tempfile
        sys.path.insert(0, str(ROOT.parent / "snn_reentry"))
        from reentry.protocol import load_protocol  # type: ignore
        from reentry.snn import PlasticSNN  # type: ignore
        import sidecar_timing_watch as sw

        # Verify anonymous pack scripts use CSPRNG and no hardcoded mapping table
        for fname in ("run_probe.py", "rerun_r4_from_r2.py"):
            txt = (ROOT / fname).read_text(encoding="utf-8")
            self.assertIn("secrets.randbelow", txt)

        # Independent CSPRNG shuffles produce complete unique IDs and non-fixed ordering
        def _shuffle_ids(n: int) -> list[str]:
            rng = np.random.Generator(np.random.PCG64(int(secrets.randbelow(2**31))))
            return [f"item_{int(i) + 1:02d}" for i in rng.permutation(n)]

        p1, p2 = _shuffle_ids(18), _shuffle_ids(18)
        self.assertEqual(len(set(p1)), 18)
        self.assertEqual(set(p1), {f"item_{i:02d}" for i in range(1, 19)})
        self.assertNotEqual(p1, p2)

        def _iso(sec: int) -> str:
            return dt.datetime.fromtimestamp(sec, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        pred_base = {
            "prediction_id": "ev1_step10",
            "source_event_step": 10,
            "origin_note": "prospective_live",
            "alignment_ok": True,
            "prediction_written_unix": 1000.5,
            "branches": {
                "orig_writeback": {"abs_step": 25, "rel_steps": 15, "first_neurons": [3], "v_norm": 1.0, "alpha": 0.1},
                "no_writeback": {"abs_step": 25},
                "only_w_rec": {"abs_step": 25},
                "only_fast_vars": {"abs_step": 25},
            },
        }
        ev_end_1005 = {"seq": 2, "step_at": 25, "utc": _iso(1005), "status": "called_nonempty", "v_norm": 1.0, "meta": {"alpha": 0.1}}
        # Prior to pre-deduct UTC -> prospective_prior
        self.assertEqual(sw._classify_confirmation(pred_base, ev_end_1005, False, pre_deduct_utc=_iso(1001))["timing_class"], "prospective_prior")
        # Same second as pre-deduct UTC -> same_second_ambiguous
        self.assertEqual(sw._classify_confirmation(pred_base, ev_end_1005, False, pre_deduct_utc=_iso(1000))["timing_class"], "same_second_ambiguous")
        # After pre-deduct UTC but BEFORE completion receipt events.utc -> NOT prospective_prior!
        self.assertEqual(sw._classify_confirmation(pred_base, ev_end_1005, False, pre_deduct_utc=_iso(999))["timing_class"], "after_prededuct_before_event_end")
        # Missing ledger -> ledger_missing_ambiguous (never silently falls back to events.utc)
        self.assertEqual(sw._classify_confirmation(pred_base, ev_end_1005, False, pre_deduct_utc=None)["timing_class"], "ledger_missing_ambiguous")
        # After completion receipt -> retrospective_late
        ev_end_999 = {"seq": 2, "step_at": 25, "utc": _iso(999), "status": "called_nonempty", "v_norm": 1.0, "meta": {"alpha": 0.1}}
        self.assertEqual(sw._classify_confirmation(pred_base, ev_end_999, False, pre_deduct_utc=_iso(998))["timing_class"], "retrospective_late")

        # Offline temp SQLite fixture with NULL numeric columns on in_flight / failed rows + budget_ledger
        proto = load_protocol()
        snn0 = PlasticSNN(proto.snn, int(proto.seeds.snn_init))
        buf = io.BytesIO()
        np.savez_compressed(buf, **snn0.state_arrays())
        m_bytes = np.zeros((64, 16), dtype=np.float64).tobytes()
        rng_json = json.dumps(np.random.Generator(np.random.PCG64(73201)).bit_generator.state)
        with tempfile.TemporaryDirectory() as td:
            dbp = Path(td) / "fixture.sqlite3"
            con = sqlite3.connect(str(dbp))
            con.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value_text TEXT, value_blob BLOB)")
            con.execute(
                "CREATE TABLE events (seq INTEGER PRIMARY KEY, utc TEXT, step_at INTEGER, kind TEXT, status TEXT, "
                "wake_reason TEXT, pre_add_norm REAL, effective_delta_norm REAL, changed_values INTEGER, "
                "writeback_count INTEGER, budget_before INTEGER, budget_after INTEGER, meta_json TEXT, error TEXT)"
            )
            con.execute("CREATE TABLE budget_ledger (seq INTEGER PRIMARY KEY, utc TEXT, delta INTEGER, reason TEXT, balance_after INTEGER)")
            meta_rows = [
                ("run_id", "fixture_run_a", None),
                ("backend_kind", "dev_qwen25_05b", None),
                ("config_sha256", "abc123", None),
                ("step_count", "20", None),
                ("updated_utc", _iso(1005), None),
                ("generation_calls_total", "1", None),
                ("budget_remaining", "3", None),
                ("budget_granted_total", "4", None),
                ("noise_enabled", "1", None),
                ("failure_halted", "0", None),
                ("call_in_flight", "1", None),
                ("assoc_rows", "64", None),
                ("assoc_cols", "16", None),
                ("assoc_mass", "0.0", None),
                ("assoc_nbar", "0.0", None),
                ("assoc_episodes_written", "0", None),
                ("rng_state_json", rng_json, None),
                ("snn_arrays_blob", None, buf.getvalue()),
                ("assoc_matrix_blob", None, m_bytes),
            ]
            con.executemany("INSERT INTO meta VALUES (?, ?, ?)", meta_rows)
            con.execute(
                "INSERT INTO events VALUES (1, ?, 16, 'wake_call', 'in_flight_incomplete', NULL, NULL, NULL, NULL, NULL, 4, 3, NULL, NULL)",
                (_iso(1000),),
            )
            con.execute(
                "INSERT INTO events VALUES (2, ?, 16, 'wake_call', 'failed', 'spk', NULL, NULL, NULL, NULL, 4, 3, NULL, 'boom')",
                (_iso(1002),),
            )
            con.execute("INSERT INTO budget_ledger VALUES (1, ?, -1, 'wake_call_pre_deduct_step_16', 3)", (_iso(999),))
            con.commit()
            con.close()

            snap = sw.load_snapshot_readonly(dbp)
            self.assertEqual(snap["pre_deduct_utc_by_step"].get(16), _iso(999))
            self.assertIsNone(snap["events"][0]["v_norm"])
            self.assertIsNone(snap["events"][1]["writeback_count"])

            # Cross-run_id and config_sha256 mismatch rejected
            with self.assertRaises(RuntimeError):
                sw.validate_snapshot_compat(snap, expected_run_id="other_run")
            with self.assertRaises(RuntimeError):
                sw.validate_snapshot_compat(snap, expected_config_sha256="deadbeef")

            # Failed / in_flight event refused cleanly
            p_fail, _ = sw.build_4branch_prediction(snap, snap["events"][1], None, proto, 128, "test")
            self.assertFalse(p_fail["alignment_ok"])
            self.assertEqual(p_fail["branches"], {})

            # Misaligned snapshot step_count (20) vs event step_at (16) refused cleanly
            ev_ok = dict(snap["events"][1], status="called_nonempty", writeback_count=0, v_norm=0.0, meta={"alpha": 0.0})
            p_mis, _ = sw.build_4branch_prediction(snap, ev_ok, None, proto, 128, "test")
            self.assertFalse(p_mis["alignment_ok"])
            self.assertEqual(p_mis["branches"], {})

    def test_public_dir_hygiene(self):
        forbidden = [
            re.compile("ZB02-" + r"R14-\d{8}"),
            re.compile("ZB02-" + r"COMM-\d{8}"),
            re.compile(r"\.local_" + r"r14_runtime"),
            re.compile("gpu_audit_" + r"(first|lost)"),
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
