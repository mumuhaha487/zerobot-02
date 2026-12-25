"""CPU unit & cross-process tests for island_free_life."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from cli import run_open_medium_fixture  # type: ignore
from free_engine import (  # type: ignore
    FreeLifeRunner,
    FreeLifeStore,
    SAMPLING_LEGACY_CTRL,
    SAMPLING_NATIVE,
    _assoc_to_arrays,
    forward_tokens_chunked,
    make_free_config,
)
from open_world import (  # type: ignore
    apply_submission_atomic,
    ensure_open_world_schema,
    format_control_envelope,
    list_active_entries,
    list_public_inbox,
    parse_independent_submission_channel,
)
from scene_memory import CenteredDeltaState, PlasticSNN, make_shared_context  # type: ignore


class _CausalAttnBlock(nn.Module):
    """Tiny causal cumulative-mean block so logits & hiddens depend genuinely on full prior KV history!"""

    def __init__(self, hidden: int, scale: float) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)
        with torch.no_grad():
            g = torch.Generator().manual_seed(int(scale * 100))
            self.proj.weight.copy_(torch.randn(hidden, hidden, generator=g) * 0.25)

    def forward(self, x: torch.Tensor, prev_sum: torch.Tensor, prev_len: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        csum = torch.cumsum(x, dim=1) + prev_sum
        lens = torch.arange(prev_len + 1, prev_len + x.shape[1] + 1, device=x.device, dtype=x.dtype).view(1, -1, 1)
        cmean = csum / lens
        h = x + torch.tanh(self.proj(cmean))
        return h, csum[:, -1:, :], prev_len + x.shape[1]


class _TinyHistoryModel(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16) -> None:
        super().__init__()
        self.vocab = vocab
        self.hidden = hidden
        self.embed = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([_CausalAttnBlock(hidden, 1.0), _CausalAttnBlock(hidden, 2.0)])
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        with torch.no_grad():
            g = torch.Generator().manual_seed(77)
            self.embed.weight.copy_(torch.randn(vocab, hidden, generator=g))
            self.lm_head.weight.copy_(torch.randn(vocab, hidden, generator=g) * 0.8)

    def forward(self, input_ids: torch.Tensor, past_key_values=None, use_cache: bool = True):
        if past_key_values is None:
            psums = [torch.zeros((1, 1, self.hidden), dtype=torch.float32) for _ in self.layers]
            plen = 0
        else:
            psums = past_key_values["sums"]
            plen = int(past_key_values["len"])
        h = self.embed(input_ids).to(torch.float32)
        new_sums = []
        new_len = plen
        for i, blk in enumerate(self.layers):
            h, ns, new_len = blk(h, psums[i], plen)
            new_sums.append(ns)
        logits = self.lm_head(h)
        # Keep EOS token (2) reachable cleanly in stochastic sampling.
        new_kv = {"sums": new_sums, "len": new_len} if use_cache else None
        return SimpleNamespace(logits=logits, past_key_values=new_kv)


class _TinyBackend:
    def __init__(self, vocab: int = 32, hidden: int = 16) -> None:
        self.torch = torch
        self.device = "cpu"
        self.hidden_size = hidden
        self.layer_index = 1
        self.stop_token_ids = (2,)
        self.model = _TinyHistoryModel(vocab, hidden).eval()
        self.layers = self.model.layers
        self.identity_info = {
            "is_formal": False,
            "kind": "test_cpu_tiny_not_9b",
            "hidden_size": hidden,
            "num_hidden_layers": 2,
            "vocab_size": vocab,
            "files_sha256": {"tiny.pt": "abc123"},
        }

    def tokenize_raw(self, text: str) -> list[int]:
        return [3 + (b % 28) for b in text.encode("utf-8")]

    def decode_tokens(self, ids: list[int]) -> str:
        return "".join(f"<{int(i)}>" for i in ids)


class TestFreeLife(unittest.TestCase):
    def test_open_medium_fixture_all_checks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = run_open_medium_fixture(Path(td) / "fix")
            self.assertTrue(res["all_checks_ok"], f"fixture failed: {res['checks']}")

    def test_chunked_vs_unchunked_kv_exact_equivalence(self) -> None:
        b = _TinyBackend()
        toks = [4, 7, 11, 20, 5, 9, 13, 18, 25, 6, 8, 12, 19, 3, 21, 14, 15]
        h_full: list[np.ndarray] = []
        h_chunk: list[np.ndarray] = []
        _, logits_full, _ = forward_tokens_chunked(b, toks, chunk_size=100, on_token_hidden=lambda h, _p: h_full.append(h.copy()))
        _, logits_chunk, _ = forward_tokens_chunked(b, toks, chunk_size=5, on_token_hidden=lambda h, _p: h_chunk.append(h.copy()))
        np.testing.assert_allclose(logits_full, logits_chunk, atol=1e-5, rtol=1e-5)
        self.assertEqual(len(h_full), len(h_chunk))
        for a, c in zip(h_full, h_chunk):
            np.testing.assert_allclose(a, c, atol=1e-5, rtol=1e-5)

    def test_pause_mid_gen_resume_new_process_exact_equivalence(self) -> None:
        b = _TinyBackend()
        proto, maps = make_shared_context(b.hidden_size)
        cfg = make_free_config(
            backend_kind="test_cpu_tiny_not_9b",
            sampling_mode=SAMPLING_NATIVE,
            model_max_ctx=512,
            chunk_size=4,
            layer_index=1,
            proto=proto,
            maps=maps,
            enable_layer18_mod=True,
            allow_non_spike_after_event=True,
            decode_seed=7001,
            noise_seed=7002,
            noise_sigma=0.12,
        )
        # Verify native_eos_only preset removes artificial penalties & truncation!
        self.assertEqual(cfg["temperature"], 1.0)
        self.assertEqual(cfg["top_p"], 1.0)
        self.assertEqual(cfg["repetition_penalty"], 1.0)
        self.assertFalse(cfg["call_budget_enabled"])
        self.assertFalse(cfg["token_cap_enabled"])

        def _make_store(home: Path) -> tuple[FreeLifeStore, dict]:
            st_obj = FreeLifeStore(home)
            snn0 = PlasticSNN(proto.snn, proto.seeds.snn_init)
            assoc0 = CenteredDeltaState.zeros(proto.snn.n_neurons, b.hidden_size)
            drng0 = np.random.Generator(np.random.PCG64(7001))
            nrng0 = np.random.Generator(np.random.PCG64(7002))
            state = st_obj.init_new(
                run_id="test_free_cont",
                backend_kind="test_cpu_tiny_not_9b",
                is_formal=False,
                identity=b.identity_info,
                config=cfg,
                snn_arrays=snn0.state_arrays(),
                assoc_arrays=_assoc_to_arrays(assoc0),
                decode_rng_state=drng0.bit_generator.state,
                noise_rng_state=nrng0.bit_generator.state,
            )
            return st_obj, state

        with tempfile.TemporaryDirectory() as td:
            # 1) Uninterrupted generation to native EOS.
            s_full, st_full = _make_store(Path(td) / "full")
            try:
                r_full = FreeLifeRunner(s_full, b, proto, maps, st_full)
                r_full.perceive_external_text("晨雾木桩潮水")
                g_full = r_full.generate_until_eos_or_boundary(decision_source="non_spike_open_opportunity")
                end_full = s_full.load_state()
            finally:
                s_full.close()

            # 2) Paused after 3 tokens, closed completely, reopened cleanly & finished to EOS!
            pause_home = Path(td) / "paused"
            s_p1, st_p1 = _make_store(pause_home)
            try:
                r_p1 = FreeLifeRunner(s_p1, b, proto, maps, st_p1)
                r_p1.perceive_external_text("晨雾木桩潮水")
                # Force pause if uninterrupted output has >= 3 tokens, else pause at 0 tokens!
                cut_at = min(3, len(g_full["output_token_ids"]))
                g_p1 = r_p1.generate_until_eos_or_boundary(
                    decision_source="non_spike_open_opportunity",
                    external_interrupt_cb=lambda n: "paused_by_user" if n >= cut_at else None,
                )
                self.assertEqual(g_p1["finish_reason"], "paused_by_user")
            finally:
                s_p1.close()

            s_p2 = FreeLifeStore(pause_home)
            st_p2 = s_p2.open_for_resume(
                expected_backend_kind="test_cpu_tiny_not_9b",
                expected_is_formal=False,
                expected_identity=b.identity_info,
                expected_config=cfg,
            )
            try:
                r_p2 = FreeLifeRunner(s_p2, b, proto, maps, st_p2)
                g_p2 = r_p2.generate_until_eos_or_boundary(decision_source="resumed_pending")
                self.assertTrue(g_p2["resumed_from_pause"])
                end_p = s_p2.load_state()
            finally:
                s_p2.close()

            self.assertEqual(g_full["output_token_ids"], g_p2["output_token_ids"])
            self.assertEqual(end_full["active_context_token_ids"], end_p["active_context_token_ids"])
            self.assertEqual(end_full["decode_rng_state"], end_p["decode_rng_state"])
            self.assertEqual(end_full["noise_rng_state"], end_p["noise_rng_state"])
            for k in end_full["snn_arrays"]:
                np.testing.assert_allclose(end_full["snn_arrays"][k], end_p["snn_arrays"][k], atol=1e-6, rtol=1e-6)
            for k in end_full["assoc_arrays"]:
                np.testing.assert_allclose(end_full["assoc_arrays"][k], end_p["assoc_arrays"][k], atol=1e-6, rtol=1e-6)

    def test_long_input_rollover_archives_prefix_keeps_full_tail(self) -> None:
        b = _TinyBackend()
        proto, maps = make_shared_context(b.hidden_size)
        cfg = make_free_config(
            backend_kind="test_cpu_tiny_not_9b",
            sampling_mode=SAMPLING_NATIVE,
            model_max_ctx=24,
            chunk_size=6,
            layer_index=1,
            proto=proto,
            maps=maps,
            enable_layer18_mod=False,
            allow_non_spike_after_event=True,
            decode_seed=8001,
            noise_seed=8002,
            noise_sigma=0.0,
        )
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "roll"
            st = FreeLifeStore(home)
            snn0 = PlasticSNN(proto.snn, proto.seeds.snn_init)
            assoc0 = CenteredDeltaState.zeros(proto.snn.n_neurons, b.hidden_size)
            drng = np.random.Generator(np.random.PCG64(8001))
            nrng = np.random.Generator(np.random.PCG64(8002))
            state = st.init_new(
                run_id="roll_test",
                backend_kind="test_cpu_tiny_not_9b",
                is_formal=False,
                identity=b.identity_info,
                config=cfg,
                snn_arrays=snn0.state_arrays(),
                assoc_arrays=_assoc_to_arrays(assoc0),
                decode_rng_state=drng.bit_generator.state,
                noise_rng_state=nrng.bit_generator.state,
            )
            try:
                runner = FreeLifeRunner(st, b, proto, maps, state)
                runner.perceive_external_text("abcdefghijkl")  # 12 tokens
                tail_text = "MNOPQRSTUVWXYZ01"  # 16 tokens -> 12+16=28 > 24!
                tail_ids = b.tokenize_raw(tail_text)
                pr = runner.perceive_external_text(tail_text)
                self.assertTrue(pr["ok"])
                # ALL 16 tail tokens MUST be preserved intact inside active_context_ids!
                self.assertEqual(runner.active_context_ids[-len(tail_ids):], tail_ids)
                self.assertGreaterEqual(runner.total_context_rollovers, 1)
                con = sqlite3.connect(str(home / "free_life.sqlite3"))
                arch_rows = con.execute("SELECT lossless, dropped_tokens_count FROM context_archive").fetchall()
                con.close()
                self.assertEqual(len(arch_rows), 1)
                self.assertEqual(arch_rows[0][0], 0)  # explicitly marked lossy!

                # Single indivisible input > model_max_ctx MUST halt honestly (never truncate tail!).
                pr_big = runner.perceive_external_text("X" * 30)
                self.assertFalse(pr_big["ok"])
                self.assertEqual(pr_big["reason"], "context_input_exceeds_model_max")
            finally:
                st.close()

    def test_quiet_no_call_and_legacy_control_mode(self) -> None:
        b = _TinyBackend()
        proto, maps = make_shared_context(b.hidden_size)
        cfg = make_free_config(
            backend_kind="test_cpu_tiny_not_9b",
            sampling_mode=SAMPLING_LEGACY_CTRL,
            model_max_ctx=128,
            chunk_size=16,
            layer_index=1,
            proto=proto,
            maps=maps,
            enable_layer18_mod=False,
            allow_non_spike_after_event=True,
            decode_seed=9001,
            noise_seed=9002,
            noise_sigma=0.0,
        )
        self.assertEqual(cfg["temperature"], 0.8)
        self.assertEqual(cfg["top_p"], 0.9)
        self.assertEqual(cfg["repetition_penalty"], 1.05)
        with tempfile.TemporaryDirectory() as td:
            st = FreeLifeStore(Path(td) / "quiet")
            snn0 = PlasticSNN(proto.snn, proto.seeds.snn_init)
            assoc0 = CenteredDeltaState.zeros(proto.snn.n_neurons, b.hidden_size)
            drng = np.random.Generator(np.random.PCG64(9001))
            nrng = np.random.Generator(np.random.PCG64(9002))
            state = st.init_new(
                run_id="quiet_test",
                backend_kind="test_cpu_tiny_not_9b",
                is_formal=False,
                identity=b.identity_info,
                config=cfg,
                snn_arrays=snn0.state_arrays(),
                assoc_arrays=_assoc_to_arrays(assoc0),
                decode_rng_state=drng.bit_generator.state,
                noise_rng_state=nrng.bit_generator.state,
            )
            try:
                runner = FreeLifeRunner(st, b, proto, maps, state)
                qr = runner.step_quiet_noise(steps=5)
                self.assertFalse(qr["fired"])
                self.assertEqual(runner.next_gen_seq, 0)  # zero model calls during quiet!
            finally:
                st.close()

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
