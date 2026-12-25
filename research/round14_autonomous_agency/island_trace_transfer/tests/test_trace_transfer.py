"""CPU unit & program-level stub tests for island_trace_transfer."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parents[1]
R14_ROOT = HERE.parent
ST_ROOT = R14_ROOT / "island_scene_trace"
for _p in (str(HERE), str(ST_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from envs_11_zh import TRANSFER_ENVS  # type: ignore
from scene_memory import CenteredDeltaState, make_shared_context, write_centered_delta  # type: ignore
from trace_analysis import build_dual_paired_blind_pack, offline_cross_key_audit  # type: ignore


class TestTraceTransfer(unittest.TestCase):
    def test_envs_disjoint_and_clean(self) -> None:
        self.assertEqual(len(TRANSFER_ENVS), 8)
        forbidden = ("？", "?", "请选择", "请回答", "任务", "喜欢", "讨厌", "有趣", "重要", "注意", "应该")
        seen = []
        for env in TRANSFER_ENVS:
            self.assertEqual(len(env.unrelated_u), 4)
            for t in (env.scene_x, *env.unrelated_u, env.novel_n):
                self.assertGreaterEqual(len(t), 15)
                for bad in forbidden:
                    self.assertNotIn(bad, t, f"{bad} in {env.env_id}: {t}")
                seen.append(t)
        self.assertEqual(len(seen), len(set(seen)))

    def test_offline_cross_key_isolates_memory_from_query(self) -> None:
        rng = np.random.Generator(np.random.PCG64(7))
        st_x = CenteredDeltaState.zeros(64, 32)
        st_x, _ = write_centered_delta(st_x, rng.normal(size=64), rng.normal(loc=5.0, size=32))
        a_y = rng.normal(size=64)
        a_yp = rng.normal(size=64)
        hy = rng.normal(loc=5.0, scale=2.0, size=32)
        hyp = rng.normal(loc=5.0, scale=2.0, size=32)
        st_y, wm_y = write_centered_delta(st_x, a_y, hy)
        st_yp, wm_yp = write_centered_delta(st_x, a_yp, hyp)
        self.assertTrue(wm_y["wrote"] and wm_yp["wrote"])
        res = offline_cross_key_audit(
            m_main=st_y.m_mat, m_swap_yp=st_yp.m_mat, m_drop_y=st_x.m_mat, m_own_yp=st_yp.m_mat,
            a_y=a_y / np.linalg.norm(a_y), a_yp=a_yp / np.linalg.norm(a_yp),
            s_cur=rng.normal(size=64), s_shuf=rng.normal(size=64),
            h_res_y=(hy - st_x.h_mu), h_res_yp=(hyp - st_x.h_mu),
        )
        self.assertGreater(res["mat_diffs"]["fro_main_minus_swap"], 0.0)
        self.assertTrue(res["same_key_swap_vs_dSelf"]["key_aY"]["valid"])
        # Exact zero matrix diff collapses cleanly without NaN
        res0 = offline_cross_key_audit(
            m_main=st_x.m_mat, m_swap_yp=st_x.m_mat, m_drop_y=st_x.m_mat, m_own_yp=st_x.m_mat,
            a_y=a_y, a_yp=a_yp, s_cur=a_y, s_shuf=a_yp,
            h_res_y=np.zeros(32), h_res_yp=np.zeros(32),
        )
        self.assertFalse(res0["same_key_swap_vs_dSelf"]["key_aY"]["valid"])

    def test_dual_paired_blind_pack_contract(self) -> None:
        cands = []
        for ei in range(2):
            for arm in ("main_Y", "zero_injection"):
                cands.append({
                    "env_id": f"transfer_{ei}",
                    "arm": arm,
                    "timing_bucket": "natural_spike_before_N",
                    "scene_X": f"scene_{ei}",
                    "text_Y": f"Y_{ei}",
                    "text_Yp": f"Yp_{ei}",
                    "unrelated_U": ("u0", "u1", "u2", "u3"),
                    "novel_obs_N": f"N_{ei}",
                    "followup_text": f"F_{ei}_{arm}",
                    "followup_status": "called_nonempty",
                    "followup_finish_reason": "length",
                })
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "pack.jsonl"
            k = Path(td) / "key.json"
            info = build_dual_paired_blind_pack(cands, p, k)
            self.assertEqual(info["count"], 8)
            rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(rows), 8)
            expected_keys = {"blind_id", "scene_X", "first_segment", "unrelated_U", "novel_obs_N", "followup_text"}
            self.assertEqual(len({r["blind_id"] for r in rows}), 8)
            for r in rows:
                self.assertEqual(set(r.keys()), expected_keys)
                self.assertTrue(r["blind_id"].startswith("t_"))
            key_data = json.loads(k.read_text(encoding="utf-8"))
            self.assertEqual(key_data["count"], 8)

    def test_program_level_stub_run_batch(self) -> None:
        import run_trace_transfer as rtt  # type: ignore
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
                x = self._emb(input_ids).to(torch.float16) if input_ids is not None else inputs_embeds.to(torch.float16)
                h = self.layers[18](x)[0]
                bsz, seqlen, _ = h.shape
                g = torch.Generator().manual_seed(int(seqlen) + 19)
                logits = torch.randn((bsz, seqlen, self.vocab), generator=g, dtype=torch.float32) + h.mean(dim=-1, keepdim=True) * 0.25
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

        proto, maps = make_shared_context(32)
        saved_mem = torch.cuda.memory_allocated
        saved_max = torch.cuda.max_memory_allocated
        saved_tok_s = rtt.MAX_NEW_TOKENS_SELF
        saved_tok_n = rtt.MAX_NEW_TOKENS_NOVEL
        saved_wait = rtt.MAX_SILENCE_WAIT
        torch.cuda.memory_allocated = lambda _d=0: 0
        torch.cuda.max_memory_allocated = lambda _d=0: 0
        rtt.MAX_NEW_TOKENS_SELF = 5
        rtt.MAX_NEW_TOKENS_NOVEL = 5
        rtt.MAX_SILENCE_WAIT = 16
        try:
            with tempfile.TemporaryDirectory() as td:
                out_dir = Path(td)
                agg = rtt.run_batch(stub, proto, maps, out_dir, env_limit=2)
                self.assertEqual(agg["n_scenes_denominator"], 2)
                self.assertEqual(agg["blind_pack"]["count"], 24)  # 2 scenes * 6 arms * 2 (Y, Y')
                self.assertTrue((out_dir / "transfer_0_states.npz").is_file())
                # Verify zero_injection hook never fired and main_Y hook fired exactly once
                conts = [json.loads(l) for l in (out_dir / "novel_continuations.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
                self.assertEqual(len(conts), 12)
                for c in conts:
                    if c["status"] == "expression_skipped":
                        continue
                    if c["arm"] == "zero_injection":
                        self.assertEqual(c["hook"]["mod_hook_calls"], 0)
                    else:
                        self.assertEqual(c["hook"]["mod_hook_calls"], 1)
        finally:
            torch.cuda.memory_allocated = saved_mem
            torch.cuda.max_memory_allocated = saved_max
            rtt.MAX_NEW_TOKENS_SELF = saved_tok_s
            rtt.MAX_NEW_TOKENS_NOVEL = saved_tok_n
            rtt.MAX_SILENCE_WAIT = saved_wait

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
