"""Verification suite for Wave 18 slow-variable isolation crossover.

Tests unit invariants (vectorized vs step-by-step, bounds, Dale signs, orthogonal
isometric readout, hook controls) AND independently recomputes archived metrics
from safe NPZ/JSONL arrays (allow_pickle=False), plus checks public hygiene.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json
from pathlib import Path
import re
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "wave17_feedback_transfer"))
sys.path.insert(0, str(ROOT.parent / "snn_reentry"))

import run_wave18 as w18  # type: ignore
import run_wave17 as w17  # type: ignore
from reentry.mapping import branch_bound, build_shared_maps, orthonormal_columns_outside  # type: ignore
from reentry.protocol import load_protocol  # type: ignore
from reentry.sampling import make_rng  # type: ignore


class TestWave18UnitInvariants(unittest.TestCase):
    def test_vectorized_crossover_matches_step_by_step(self):
        proto = load_protocol()
        cfg = proto.snn
        snn_a = w18.DualSlowSNN(cfg, proto.seeds.snn_init)
        snn_b = w18.DualSlowSNN(cfg, proto.seeds.snn_init)
        rng = make_rng(12345)
        for _ in range(25):
            snn_a.step(u=rng.normal(0.0, 1.0, size=cfg.n_input_features), plastic=True)
            snn_b.step(u=rng.normal(0.0, 1.0, size=cfg.n_input_features), plastic=True)

        # Verify slow-variable constraints
        self.assertAlmostEqual(float(np.mean(snn_a.theta)), 0.0, places=12)
        self.assertLessEqual(float(np.linalg.norm(snn_a.theta)), w18.THETA_MAX + 1e-12)
        self.assertTrue(np.all(np.diag(snn_a.w_rec) == 0.0))
        self.assertTrue(np.all(snn_a.w_rec[:, : cfg.n_exc] >= 0.0))
        self.assertTrue(np.all(snn_a.w_rec[:, : cfg.n_exc] <= cfg.w_max))
        self.assertTrue(np.all(snn_a.w_rec[:, cfg.n_exc :] <= 0.0))
        self.assertTrue(np.all(snn_a.w_rec[:, cfg.n_exc :] >= -cfg.w_max))

        # Vectorized batch vs scalar reference
        combos = [
            (snn_a.theta, snn_a.w_rec),
            (snn_a.theta, snn_b.w_rec),
            (snn_b.theta, snn_a.w_rec),
            (np.zeros(cfg.n_neurons), snn_a.w_init),
        ]
        noise = w18.make_noise_stream(99999, w18.NOISE_TOTAL_STEPS, cfg.n_neurons, float(cfg.noise_sigma))
        th_b = np.stack([c[0] for c in combos], axis=0)
        w_b = np.stack([c[1] for c in combos], axis=0)
        n_b = np.repeat(noise[None, :, :], len(combos), axis=0)
        ev_b, sw_b = w18.run_crossover_batch(th_b, w_b, n_b, cfg)

        for i, (th, w) in enumerate(combos):
            ref = w18.DualSlowSNN(cfg, proto.seeds.snn_init)
            ref.theta = th.copy()
            ref.w_rec = w.copy()
            ref.reset_fast()
            ev_ref = -1
            win_ref = np.zeros((w18.READOUT_WINDOW, cfg.n_neurons), dtype=np.uint8)
            for t in range(w18.NOISE_TOTAL_STEPS):
                step = t + 1
                sp = ref.step(u=None, noise=noise[t], plastic=False)
                if ev_ref == -1 and step <= w18.PROBE_WAIT_STEPS and int(sp.sum()) >= int(cfg.event_min_spikes):
                    ev_ref = step
                if ev_ref > 0 and ev_ref <= step < ev_ref + w18.READOUT_WINDOW:
                    win_ref[step - ev_ref] = sp.astype(np.uint8)
            self.assertEqual(int(ev_b[i]), ev_ref)
            self.assertTrue(np.array_equal(sw_b[i], win_ref))

    def test_readout_linearity_zero_preservation_bound_and_orth_sham(self):
        proto = load_protocol()
        maps = build_shared_maps(hidden_dim=w17.HIDDEN, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)
        ref = w18.DualSlowSNN(proto.snn, proto.seeds.snn_init)
        w_in = ref.input_weights
        b_in = maps.bn_input
        a_mat = w_in @ b_in
        b_orth = orthonormal_columns_outside(w17.HIDDEN, 16, b_in.T, make_rng(w18.SHAM_ORTH_SEED)).T
        a_sham = w_in @ b_orth
        gamma = float(proto.branch.gamma)
        bound = branch_bound(gamma, proto.branch.rank)

        # Zero and constant vectors produce exact zero delta
        for z in (np.zeros(64), np.full(64, 3.0)):
            d, rn, pn = w18.readout_delta_from_response(z, a_mat, gamma, bound)
            self.assertEqual(rn, 0.0)
            self.assertEqual(pn, 0.0)
            self.assertTrue(np.all(d == 0.0))

        # Small signal is NOT normalized up to bound; large signal IS capped at bound
        y_small = np.zeros(64)
        y_small[0] = 1.0
        d1, rn1, pn1 = w18.readout_delta_from_response(y_small, a_mat, gamma, bound)
        d2, rn2, pn2 = w18.readout_delta_from_response(2.0 * y_small, a_mat, gamma, bound)
        self.assertLess(pn1, bound * 0.8)
        self.assertAlmostEqual(pn2, 2.0 * pn1, places=12)
        self.assertAlmostEqual(rn1, pn1, places=12)

        d_big, rn_big, pn_big = w18.readout_delta_from_response(100.0 * y_small, a_mat, gamma, bound)
        self.assertGreater(rn_big, bound)
        self.assertAlmostEqual(pn_big, bound, places=12)
        self.assertAlmostEqual(float(np.linalg.norm(d_big)), bound, places=12)

        # Isometric equal-norm orthogonal sham
        d_s, rn_s, pn_s = w18.readout_delta_from_response(y_small, a_sham, gamma, bound)
        self.assertAlmostEqual(rn_s, rn1, places=12)
        self.assertAlmostEqual(pn_s, pn1, places=12)
        self.assertAlmostEqual(float(np.dot(d1, d_s)), 0.0, places=12)

    def test_first_gen_matches_wave17_tokens(self):
        proto = load_protocol()
        model = w17.ToyCausalLM(w18.MODEL_SEED)
        scene = w17.make_neutral_tokens(w18.SCENE_SEED_BASE, w18.SCENE_LEN)
        g17 = w17.generate_first(model, scene, w18.DECODE_A_BASE, proto)
        g18 = w18.generate_first_with_logits(model, scene, w18.DECODE_A_BASE, proto)
        self.assertEqual(g17["tokens"], g18["tokens"])
        self.assertEqual(g17["finish_reason"], g18["finish_reason"])
        self.assertEqual(g18["logits_steps"].dtype, np.float32)


class TestWave18ArchivedRecomputation(unittest.TestCase):
    def test_safe_npz_recomputes_summary_and_invariants(self):
        data_dir = ROOT / "data"
        summary = json.loads((data_dir / "wave18_summary.json").read_text(encoding="utf-8"))
        scenes = [json.loads(line) for line in (data_dir / "wave18_scenes.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(scenes), w18.N_SCENES)
        self.assertEqual(summary["run_id"], w18.RUN_ID)

        with np.load(data_dir / "wave18_trials.npz", allow_pickle=False) as z:
            recomputed = w18.analyze_results(
                event_steps=z["event_steps"],
                spikes_win=z["spikes_win"],
                snn_logits=z["snn_logits"],
                snn_sham_logits=z["snn_sham_logits"],
                snn_delta_norms=z["snn_delta_norms"],
                ns_logits=z["ns_logits"],
                ns_sham_logits=z["ns_sham_logits"],
                ns_delta_norms=z["ns_delta_norms"],
                first_logits_a=z["first_logits_a"],
                first_logits_b=z["first_logits_b"],
                first_n_logits_a=z["first_n_logits_a"],
                first_n_logits_b=z["first_n_logits_b"],
                first_len_a=z["first_len_a"],
                first_len_b=z["first_len_b"],
                stage1_w_diff_fro=z["stage1_w_diff_fro"],
                stage1_theta_diff_l2=z["stage1_theta_diff_l2"],
                stage1_silence_spikes=z["stage1_silence_spikes"],
                no_learning_ab_max_diff=summary["analysis"]["no_learning_A_vs_B_max_abs_diff"],
            )
            # Slow-variable norms match saved matrices
            for s in range(w18.N_SCENES):
                wd = float(np.linalg.norm(z["w_a_post512"][s] - z["w_b_post512"][s]))
                td = float(np.linalg.norm(z["theta_a_post512"][s] - z["theta_b_post512"][s]))
                self.assertAlmostEqual(wd, float(z["stage1_w_diff_fro"][s, 2]), places=12)
                self.assertAlmostEqual(td, float(z["stage1_theta_diff_l2"][s, 2]), places=12)
                self.assertAlmostEqual(float(np.mean(z["theta_a_post512"][s])), 0.0, places=12)
                self.assertLessEqual(float(np.linalg.norm(z["theta_a_post512"][s])), w18.THETA_MAX + 1e-12)
                self.assertAlmostEqual(float(np.mean(z["theta_b_post512"][s])), 0.0, places=12)
                self.assertLessEqual(float(np.linalg.norm(z["theta_b_post512"][s])), w18.THETA_MAX + 1e-12)

            # Program bug sentinel == 0
            self.assertEqual(recomputed["program_bug_alert_count"], 0)
            self.assertEqual(summary["analysis"]["program_bug_alert_count"], 0)

            # Same-body fake swap floor == exact 0
            sham_swap = recomputed["pairs"]["sham_swap"]
            self.assertEqual(sham_swap["scene_any_post7_units_differ"], 0)
            self.assertEqual(sham_swap["scene_has_tv_nonzero"], 0)
            if sham_swap["scene_tv"]["n"] > 0:
                self.assertEqual(sham_swap["scene_tv"]["max"], 0.0)

            # Recomputed summary matches archived summary exactly
            self.assertEqual(
                recomputed["stage1_divergence"]["post_512_w_diff_nonzero_scenes"],
                summary["analysis"]["stage1_divergence"]["post_512_w_diff_nonzero_scenes"],
            )
            for pname in [p[0] for p in w18.PAIR_SPECS]:
                self.assertEqual(
                    recomputed["pairs"][pname]["trial_counts"],
                    summary["analysis"]["pairs"][pname]["trial_counts"],
                    pname,
                )
                self.assertEqual(
                    recomputed["pairs"][pname]["scene_tv"],
                    summary["analysis"]["pairs"][pname]["scene_tv"],
                    pname,
                )
                self.assertEqual(
                    recomputed["pairs"][pname]["scene_cos_hist"],
                    summary["analysis"]["pairs"][pname]["scene_cos_hist"],
                    pname,
                )
            for mname in w18.NON_SPIKING_NAMES:
                self.assertEqual(
                    recomputed["non_spiking_controls"][mname]["scene_tv"],
                    summary["analysis"]["non_spiking_controls"][mname]["scene_tv"],
                    mname,
                )
                self.assertEqual(
                    recomputed["non_spiking_controls"][mname]["scene_cos_hist"],
                    summary["analysis"]["non_spiking_controls"][mname]["scene_cos_hist"],
                    mname,
                )

            # Hook path controls exact zero on single token 7
            self.assertEqual(summary["hook_path_controls"]["zero_hook_vs_no_hook_max_abs"], 0.0)
            self.assertEqual(summary["hook_path_controls"]["empty_hook_vs_no_hook_max_abs"], 0.0)
            self.assertEqual(summary["hook_path_controls"]["zero_hook_vs_empty_hook_max_abs"], 0.0)

            # Orthogonality checks
            self.assertLess(summary["orthogonal_map_checks"]["b_in_orth_max_dot"], 1e-12)
            self.assertLess(summary["orthogonal_map_checks"]["a_mat_vs_a_sham_max_dot"], 1e-12)

            # No-learning A == B == init
            self.assertEqual(summary["analysis"]["no_learning_A_vs_B_max_abs_diff"], 0.0)

    def test_public_files_contain_no_private_ids_or_paths(self):
        # Construct forbidden patterns dynamically so this test file itself stays clean.
        forbidden = [
            re.compile("ZB02-" + r"R14-\d{8}"),
            re.compile("ZB02-" + r"COMM-\d{8}"),
            re.compile(r"\.local_" + r"r14_runtime"),
            re.compile("D:" + r"[/\\]project", re.IGNORECASE),
            re.compile("C:" + r"[/\\]Users", re.IGNORECASE),
        ]
        for p in ROOT.rglob("*"):
            if not p.is_file() or p.suffix not in (".md", ".py", ".json", ".jsonl"):
                continue
            txt = p.read_text(encoding="utf-8")
            for pat in forbidden:
                self.assertIsNone(pat.search(txt), f"forbidden pattern {pat.pattern} in {p.relative_to(ROOT)}")


if __name__ == "__main__":
    unittest.main()
