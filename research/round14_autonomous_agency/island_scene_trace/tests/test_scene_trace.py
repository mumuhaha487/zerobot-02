"""CPU unit tests for island_scene_trace (no GPU / model weights required)."""
from __future__ import annotations

from pathlib import Path
import json
import re
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from envs_zh import NATURAL_LIFE_EVENTS, SCENE_ENVS  # type: ignore
from scene_memory import (  # type: ignore
    CenteredDeltaState,
    PlasticSNN,
    compute_single_step_fused,
    keyfree_mean_hres_readout,
    keyfree_mean_readout,
    legacy_mean_m_diagnostic,
    make_matched_readout,
    make_shared_context,
    matrix_spectrum_stats,
    shuffled_key_readout,
    step0_distribution_metrics,
    token_bias_alignment,
    write_centered_delta,
)


class TestSceneTrace(unittest.TestCase):
    def test_envs_disjoint_and_objective(self) -> None:
        self.assertEqual(len(SCENE_ENVS), 8)
        all_texts = []
        forbidden = ("？", "?", "请选择", "请回答", "任务", "喜欢", "讨厌", "有趣", "重要", "注意", "应该")
        for env in SCENE_ENVS:
            self.assertEqual(len(env.unrelated), 4)
            texts = [env.scene, *env.unrelated, env.replacement]
            for t in texts:
                self.assertTrue(len(t) >= 15)
                for bad in forbidden:
                    self.assertNotIn(bad, t, f"forbidden cue {bad} in {env.env_id}: {t}")
                all_texts.append(t)
        for t in NATURAL_LIFE_EVENTS:
            for bad in forbidden:
                self.assertNotIn(bad, t)
            all_texts.append(t)
        self.assertEqual(len(all_texts), len(set(all_texts)), "duplicate text found across environments")

    def test_prior_only_mean_and_first_episode_preserved(self) -> None:
        rng = np.random.Generator(np.random.PCG64(123))
        st0 = CenteredDeltaState.zeros(64, 32)
        a1 = rng.normal(size=64)
        h1 = rng.normal(loc=5.0, scale=1.0, size=32)
        st1, m1 = write_centered_delta(st0, a1, h1)
        self.assertTrue(m1["wrote"])
        # First episode keeps full signal (prior mean = 0)
        self.assertAlmostEqual(m1["h_res_l2"], float(np.linalg.norm(h1)), places=10)
        self.assertGreater(float(np.linalg.norm(st1.m_mat)), 0.0)
        # Future episode cannot alter already-computed first residual or prior mean used at ep 2
        a2 = rng.normal(size=64)
        h2 = rng.normal(loc=5.0, scale=1.0, size=32)
        st2_a, m2_a = write_centered_delta(st1, a2, h2)
        st2_b, m2_b = write_centered_delta(st1, a2, h2)
        self.assertAlmostEqual(m2_a["h_res_l2"], float(np.linalg.norm(h2 - h1)), places=10)
        np.testing.assert_allclose(st2_a.m_mat, st2_b.m_mat)
        # Adding episode 3 does not retroactively modify st2_a
        st2_snap = st2_a.m_mat.copy()
        _st3, _ = write_centered_delta(st2_a, rng.normal(size=64), rng.normal(size=32))
        np.testing.assert_array_equal(st2_a.m_mat, st2_snap)

    def test_zero_stays_zero_and_matched_readout_no_inflation(self) -> None:
        h0 = np.ones(16, dtype=np.float64) * 2.0
        zero = np.zeros(16, dtype=np.float64)
        fused, st = compute_single_step_fused(h0, zero, 10.0)
        np.testing.assert_array_equal(fused, h0)
        self.assertEqual(st["alpha"], 0.0)
        self.assertEqual(st["effective_delta_norm"], 0.0)
        out, info = make_matched_readout(zero, 5.0)
        np.testing.assert_array_equal(out, zero)
        self.assertEqual(info["scaled_norm"], 0.0)
        # Near-zero rounding noise MUST NOT be amplified by make_matched_readout
        tiny = np.full(16, 1e-12, dtype=np.float64)
        out_tiny, info_tiny = make_matched_readout(tiny, 5.0)
        np.testing.assert_array_equal(out_tiny, np.zeros(16, dtype=np.float64))
        self.assertEqual(info_tiny["skipped_near_zero"], 1.0)
        # Non-zero scales cleanly to target norm
        v = np.array([3.0, 4.0] + [0.0] * 14, dtype=np.float64)
        out2, info2 = make_matched_readout(v, 10.0)
        self.assertAlmostEqual(float(np.linalg.norm(out2)), 10.0, places=10)
        self.assertAlmostEqual(info2["scale"], 2.0, places=10)

    def test_spectrum_and_controls(self) -> None:
        rng = np.random.Generator(np.random.PCG64(999))
        st = CenteredDeltaState.zeros(64, 32)
        h_res_list = []
        for _ in range(6):
            h = rng.normal(loc=10.0, scale=2.0, size=32)
            hr = h - st.h_mu
            st, wm = write_centered_delta(st, rng.normal(size=64), h)
            if wm["wrote"]:
                h_res_list.append(hr)
        sp = matrix_spectrum_stats(st.m_mat)
        self.assertGreater(sp["effective_rank"], 1.5)
        self.assertLess(sp["s1_energy_frac"], 0.95)
        # Legacy mean(M, axis=0) MUST collapse to numerical zero under centered keys!
        self.assertLess(legacy_mean_m_diagnostic(st.m_mat), 1e-12)
        # New key-free mean of pre-update h_res MUST be genuinely non-zero!
        v_mean_hres = keyfree_mean_hres_readout(h_res_list)
        self.assertGreater(float(np.linalg.norm(v_mean_hres)), 1.0)
        # Centered prior-mean delta should beat uncentered outer-product dominance (typically >0.99)
        s = rng.normal(size=64)
        v_shuf, _ = shuffled_key_readout(st.m_mat, s, 42)
        v_mean_legacy = keyfree_mean_readout(st.m_mat)
        self.assertEqual(v_shuf.shape, (32,))
        self.assertEqual(v_mean_legacy.shape, (32,))
        # Distribution & token bias checks
        l1 = np.log(np.array([0.7, 0.2, 0.1]))
        l2 = np.log(np.array([0.1, 0.2, 0.7]))
        d = step0_distribution_metrics(l1, l2)
        self.assertAlmostEqual(d["tv"], 0.6, places=10)
        tb = token_bias_alignment(l1, l2, [0, 0], 3)
        self.assertGreater(tb["mean_delta_logp"], 1.0)

    def test_shared_snn_protocol_reuse(self) -> None:
        proto, maps = make_shared_context(64)
        self.assertEqual(proto.model.capture_layer_index, 18)
        self.assertEqual(maps.bn_input.shape, (16, 64))
        snn = PlasticSNN(proto.snn, proto.seeds.snn_init)
        self.assertEqual(snn.w_rec.shape, (64, 64))

    def test_program_level_smoke_with_stub_backend(self) -> None:
        # Exercise real run_natural_life_trace + run_controlled_envs + real sample_next_token signature
        import run_scene_trace as rst  # type: ignore
        import torch

        class _StubLayer(torch.nn.Module):
            def forward(self, x):
                return (x,)

        class _StubOut:
            def __init__(self, logits, past_kv=None):
                self.logits = logits
                self.past_key_values = past_kv

        class _StubModel:
            def __init__(self, hidden: int, vocab: int):
                self.hidden = hidden
                self.vocab = vocab
                self.layers = [_StubLayer() for _ in range(20)]
                self._emb = torch.nn.Embedding(vocab, hidden)

            def get_input_embeddings(self):
                return self._emb

            def __call__(self, input_ids=None, inputs_embeds=None, past_key_values=None, use_cache=False):
                if input_ids is not None:
                    x = self._emb(input_ids).to(torch.float16)
                else:
                    x = inputs_embeds.to(torch.float16)
                h = self.layers[18](x)[0]
                bsz, seqlen, _ = h.shape
                g = torch.Generator().manual_seed(int(seqlen) + 7)
                logits = torch.randn((bsz, seqlen, self.vocab), generator=g, dtype=torch.float32) + h.mean(dim=-1, keepdim=True) * 0.1
                return _StubOut(logits, past_kv=("kv_stub",) if use_cache else None)

        stub = object.__new__(rst.YiBaseBackend)
        stub.torch = torch
        stub.device = "cpu"
        stub.layer_index = 18
        stub.hidden_size = 32
        stub.num_hidden_layers = 20
        stub.vocab_size = 64
        stub.model_vocab_size = 64
        stub.bos_token_id = 1
        stub.bos_source = "stub"
        stub.stop_token_ids = (2,)
        stub.model = _StubModel(32, 64)
        stub.layers = stub.model.layers
        stub.tokenize_raw = lambda text: [3 + (ord(c) % 50) for c in text[:8]]
        stub.decode_tokens = lambda ids: "".join(chr(65 + (i % 26)) for i in ids)
        # Override cuda telemetry calls safely for CPU stub
        orig_gen_wake = rst.YiBaseBackend.generate_wake
        def _cpu_gen_wake(self, **kw):
            saved = torch.cuda.memory_allocated
            saved_max = torch.cuda.max_memory_allocated
            torch.cuda.memory_allocated = lambda _d=0: 0
            torch.cuda.max_memory_allocated = lambda _d=0: 0
            try:
                return orig_gen_wake(self, **kw)
            finally:
                torch.cuda.memory_allocated = saved
                torch.cuda.max_memory_allocated = saved_max
        stub.generate_wake = _cpu_gen_wake.__get__(stub, rst.YiBaseBackend)

        proto, maps = make_shared_context(32)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            # Keep stub fast
            saved_nat = rst.NATURAL_BETWEEN_FACTS
            saved_tail = rst.NATURAL_POST_TAIL
            saved_tok = rst.MAX_NEW_TOKENS_GEN
            saved_wait = rst.MAX_SILENCE_WAIT
            rst.NATURAL_BETWEEN_FACTS = 4
            rst.NATURAL_POST_TAIL = 8
            rst.MAX_NEW_TOKENS_GEN = 4
            rst.MAX_SILENCE_WAIT = 16
            try:
                nat = rst.run_natural_life_trace(stub, proto, maps, out_dir)
                ctrl = rst.run_controlled_envs(stub, proto, maps, out_dir, env_limit=2)
            finally:
                rst.NATURAL_BETWEEN_FACTS = saved_nat
                rst.NATURAL_POST_TAIL = saved_tail
                rst.MAX_NEW_TOKENS_GEN = saved_tok
                rst.MAX_SILENCE_WAIT = saved_wait
            self.assertEqual(nat["counts"]["facts_perceived"], 6)
            self.assertEqual(ctrl["n_envs"], 2)
            self.assertEqual(ctrl["blind_pack_count"], 16)
            self.assertTrue((out_dir / "blind_scene_pack.jsonl").is_file())
            pack_lines = [json.loads(l) for l in (out_dir / "blind_scene_pack.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(pack_lines), 16)
            for row in pack_lines:
                self.assertNotIn("arm", row)
                self.assertNotIn("env_id", row)
                self.assertTrue(row["blind_id"].startswith("s_"))

    def test_public_source_hygiene(self) -> None:
        # Guard against leaking local paths, task codes, session ids, or fixed blind seeds
        bad_patterns = [
            r"D:\\project",
            r"C:\\Users",
            r"\.local_r14_runtime",
            r"/content/",
            r"ZB02-",
            r"zerobot-r14-",
        ]
        for p in HERE.rglob("*"):
            if not p.is_file() or p.suffix not in (".py", ".md") or p.name == Path(__file__).name:
                continue
            txt = p.read_text(encoding="utf-8")
            for pat in bad_patterns:
                self.assertIsNone(re.search(pat, txt), f"hygiene match {pat} in {p.name}")


if __name__ == "__main__":
    unittest.main()
