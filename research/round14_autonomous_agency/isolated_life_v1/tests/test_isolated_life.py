"""Unit and contract tests for isolated_life_v1 (schema v2)."""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json
from pathlib import Path
import re
import sqlite3
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backends import (
    FORMAL_MANIFEST_KIND,
    BackendAssetError,
    FormalYiAdapter,
    PerceptionResult,
    WakeGenerationResult,
    _generate_single_step_intervention,
    _perceive_all_tokens,
    discover_complete_qwen_snapshot,
    verify_formal_trusted_manifest,
)
import cli
from engine import (
    ASSOC_STEP_DECAY,
    IslandEngine,
    bound_activity,
    read_episode_memory,
    snn_activity_snapshot,
    write_episode_memory,
)
from reentry.protocol import FormalAssetError, load_protocol, sha256_file  # type: ignore
from store import (
    ArchiveExistsError,
    ConcurrentWriterError,
    CorruptStateError,
    IslandStore,
    StateMismatchError,
    default_home_for_backend,
    read_status_readonly,
    refill_budget_standalone,
)


class _FakeBackend:
    def __init__(
        self,
        *,
        backend_kind="dev_qwen25_05b",
        is_formal=False,
        hidden_size=64,
        fail_mode=None,
        mid_call_check=None,
    ):
        self.backend_kind = backend_kind
        self.is_formal = is_formal
        self.hidden_size = hidden_size
        self.fail_mode = fail_mode  # None | "result_failed" | "raise" | "direct_end"
        self.mid_call_check = mid_call_check
        self.perceive_calls = 0
        self.perceive_tokens_seen = 0
        self.wake_calls = 0

    def identity(self):
        return {
            "backend_kind": self.backend_kind,
            "is_formal": self.is_formal,
            "model_type": "qwen2",
            "hidden_size": self.hidden_size,
            "num_hidden_layers": 24,
            "vocab_size": 128,
            "confirmed_bos_token_id": None,
            "stop_token_ids": [1, 2],
        }

    def perceive_event(self, text, *, capture_layer_index, max_tokens, on_token_hidden):
        if len(text) > max_tokens:
            raise ValueError(f"输入过长：{len(text)} > {max_tokens}")
        self.perceive_calls += 1
        n_tok = max(1, len(text))
        self.perceive_tokens_seen += n_tok
        rng = np.random.Generator(np.random.PCG64(sum(ord(c) for c in text) + 17))
        for pos in range(n_tok):
            on_token_hidden(rng.normal(0.0, 2.0, size=self.hidden_size), pos)
        return PerceptionResult(input_token_ids=list(range(10, 10 + n_tok)), hidden_steps=n_tok, dtype="torch.float32")

    def generate_wake(
        self,
        *,
        capture_layer_index,
        modulation_layer_index,
        max_new_tokens,
        decode_seed,
        temperature,
        top_p,
        repetition_penalty,
        read_v,
        nbar,
        on_generated_hidden,
    ):
        self.wake_calls += 1
        if self.mid_call_check is not None:
            self.mid_call_check()
        rng = np.random.Generator(np.random.PCG64(decode_seed))
        if self.fail_mode == "raise":
            on_generated_hidden(rng.normal(0.0, 5.0, size=self.hidden_size), 0, 99)
            raise RuntimeError("boom mid generation")
        if self.fail_mode == "result_failed":
            on_generated_hidden(rng.normal(0.0, 5.0, size=self.hidden_size), 0, 99)
            return WakeGenerationResult(
                status="failed",
                start_kind="zero_inputs_embeds_no_bos",
                start_input_ids=[],
                output_token_ids=[99],
                output_text="半截",
                finish_reason="error",
                dtype="torch.float32",
                h0_norm=10.0,
                v_norm=float(np.linalg.norm(read_v)),
                alpha=0.1,
                effective_delta_norm=1.0,
                changed_values=self.hidden_size,
                mod_hook_calls=1,
                writeback_count=0,
                error="SimulatedFailure: result failed",
            )
        if self.fail_mode == "direct_end":
            return WakeGenerationResult(
                status="called_direct_end",
                start_kind="zero_inputs_embeds_no_bos",
                start_input_ids=[],
                output_token_ids=[],
                output_text="",
                finish_reason="stop",
                dtype="torch.float32",
                h0_norm=10.0,
                v_norm=float(np.linalg.norm(read_v)),
                alpha=0.0,
                effective_delta_norm=0.0,
                changed_values=0,
                mod_hook_calls=1,
                writeback_count=0,
            )
        on_generated_hidden(rng.normal(0.0, 2.0, size=self.hidden_size), 0, 42)
        return WakeGenerationResult(
            status="called_nonempty",
            start_kind="zero_inputs_embeds_no_bos",
            start_input_ids=[],
            output_token_ids=[42],
            output_text="实际发言",
            finish_reason="stop",
            dtype="torch.float32",
            h0_norm=10.0,
            v_norm=float(np.linalg.norm(read_v)),
            alpha=0.2 if float(np.linalg.norm(read_v)) > 0 else 0.0,
            effective_delta_norm=2.0 if float(np.linalg.norm(read_v)) > 0 else 0.0,
            changed_values=self.hidden_size if float(np.linalg.norm(read_v)) > 0 else 0,
            mod_hook_calls=1,
            writeback_count=1,
        )


class TestIsolatedLifeV2Contracts(unittest.TestCase):
    def test_snapshot_discovery_and_default_homes_isolated(self):
        snap = discover_complete_qwen_snapshot()
        self.assertTrue((snap / "config.json").is_file())
        self.assertNotEqual(default_home_for_backend("dev"), default_home_for_backend("formal"))
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(BackendAssetError):
                discover_complete_qwen_snapshot(Path(td))

    def test_formal_trusted_manifest_checks(self):
        proto = load_protocol()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mp = root / "base"
            ap = root / "v18"
            mp.mkdir()
            ap.mkdir()
            (mp / "config.json").write_text(json.dumps({
                "model_type": "llama", "hidden_size": 4096, "num_hidden_layers": 48, "vocab_size": 64000
            }), encoding="utf-8")
            (mp / "tokenizer.json").write_text("{}", encoding="utf-8")
            (mp / "model-00001.safetensors").write_bytes(b"fake-base")
            (ap / "adapter_config.json").write_text(json.dumps({
                "base_model_name_or_path": "wrong/other-base"
            }), encoding="utf-8")
            (ap / "adapter_model.safetensors").write_bytes(b"fake-adp")
            mf = root / "manifest.json"
            manifest = {
                "manifest_kind": FORMAL_MANIFEST_KIND,
                "expected_base_name_or_path": proto.model.expected_base,
                "expected_base_model_type": "llama",
                "expected_hidden_size": 4096,
                "expected_num_hidden_layers": 48,
                "expected_vocab_size": 64000,
                "base_files_sha256": {
                    "config.json": sha256_file(mp / "config.json"),
                    "tokenizer.json": sha256_file(mp / "tokenizer.json"),
                    "model-00001.safetensors": sha256_file(mp / "model-00001.safetensors"),
                },
                "adapter_files_sha256": {
                    "adapter_config.json": sha256_file(ap / "adapter_config.json"),
                    "adapter_model.safetensors": sha256_file(ap / "adapter_model.safetensors"),
                },
            }
            mf.write_text(json.dumps(manifest), encoding="utf-8")

            # Missing manifest rejected
            with self.assertRaises(FormalAssetError):
                FormalYiAdapter(mp, ap, "", proto, root / "env")
            # Wrong adapter base declaration rejected even when hashes match
            with self.assertRaises(FormalAssetError):
                verify_formal_trusted_manifest(mp, ap, mf, proto.model.expected_base)
            # Fix base declaration -> passes manifest check; then hash tamper fails
            (ap / "adapter_config.json").write_text(json.dumps({
                "base_model_name_or_path": proto.model.expected_base
            }), encoding="utf-8")
            manifest["adapter_files_sha256"]["adapter_config.json"] = sha256_file(ap / "adapter_config.json")
            mf.write_text(json.dumps(manifest), encoding="utf-8")
            audit = verify_formal_trusted_manifest(mp, ap, mf, proto.model.expected_base)
            self.assertEqual(audit["expected_base_model_type"], "llama")
            # Unmanifested extra weight shard rejected
            (mp / "model-00002.safetensors").write_bytes(b"sneaky")
            with self.assertRaises(FormalAssetError):
                verify_formal_trusted_manifest(mp, ap, mf, proto.model.expected_base)
            (mp / "model-00002.safetensors").unlink()
            # Tampered weight hash rejected
            (mp / "model-00001.safetensors").write_bytes(b"tampered")
            with self.assertRaises(FormalAssetError):
                verify_formal_trusted_manifest(mp, ap, mf, proto.model.expected_base)

    def test_assoc_memory_equations_subthreshold_and_silent_decay(self):
        # Zero key or hbar does not write
        m0 = np.zeros((64, 16))
        m1, mass1, nbar1, ep1, wrote1 = write_episode_memory(m0, 0.0, 0.0, 0, np.zeros(64), np.ones(16))
        self.assertFalse(wrote1)
        self.assertEqual(ep1, 0)
        self.assertEqual(mass1, 0.0)
        # Small signal is NOT inflated up to 1.0
        a_small = np.zeros(64)
        a_small[0] = 0.05
        self.assertAlmostEqual(float(np.linalg.norm(bound_activity(a_small))), 0.05, places=12)
        # Episode 1 writes at full native scale (cold-start debias beta=1.0)
        hbar = np.full(16, 10.0)
        m1, mass1, nbar1, ep1, wrote1 = write_episode_memory(m0, 0.0, 0.0, 0, a_small, hbar)
        self.assertTrue(wrote1)
        self.assertEqual(ep1, 1)
        self.assertAlmostEqual(nbar1, float(np.linalg.norm(hbar)), places=12)
        self.assertAlmostEqual(float(np.linalg.norm(m1)), 0.05 * float(np.linalg.norm(hbar)), places=12)
        # Silent decay reduces M and mass, does NOT decay nbar -> read magnitude genuinely drops
        m_dec = m1 * (ASSOC_STEP_DECAY ** 1000)
        mass_dec = mass1 * (ASSOC_STEP_DECAY ** 1000)
        self.assertLess(float(np.linalg.norm(m_dec)), 0.4 * float(np.linalg.norm(m1)))
        self.assertLess(mass_dec, 0.4 * mass1)

    def test_single_step_intervention_zero_noop_and_full_writeback(self):
        import torch
        import torch.nn as nn

        class _ToyLayer(nn.Module):
            def forward(self, x):
                return x + 1.0  # ensure nonzero h0 even from zero_emb

        class _ToyTok:
            eos_token_id = 2

            def __len__(self):
                return 32

            def decode(self, ids, skip_special_tokens=False):
                return ",".join(str(i) for i in ids)

        class _ToyOut:
            def __init__(self, logits, past):
                self.logits = logits
                self.past_key_values = past

        class _ToyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(32, 16)
                self.layers = nn.ModuleList([_ToyLayer(), _ToyLayer()])

            def get_input_embeddings(self):
                return self.emb

            def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, past_key_values=None, use_cache=True, return_dict=True):
                h = inputs_embeds.clone() if inputs_embeds is not None else self.emb(input_ids)
                for lyr in self.layers:
                    h = lyr(h)
                logits = torch.full((1, h.shape[1], 32), -10.0, dtype=torch.float32)
                logits[0, -1, 5] = 10.0
                return _ToyOut(logits, (h.detach(),))

        tm = _ToyModel()
        # 1) Zero history (read_v=0) -> exact no-op
        seen0 = []
        r0 = _generate_single_step_intervention(
            torch_mod=torch, model=tm, layers=tm.layers, tokenizer=_ToyTok(),
            stop_ids=(2,), confirmed_bos_id=None, hidden_size=16,
            capture_layer_index=1, modulation_layer_index=1, max_new_tokens=3,
            decode_seed=1, temperature=0.0, top_p=1.0, repetition_penalty=1.0,
            read_v=np.zeros(16), nbar=0.0,
            on_generated_hidden=lambda h, idx, tok: seen0.append((idx, tok)),
        )
        self.assertEqual(r0.alpha, 0.0)
        self.assertEqual(r0.effective_delta_norm, 0.0)
        self.assertEqual(r0.changed_values, 0)
        self.assertEqual(r0.mod_hook_calls, 1)  # step 0 ONLY!
        self.assertEqual(r0.writeback_count, 3)  # all 3 generated tokens including len cap!
        self.assertEqual(seen0, [(0, 5), (1, 5), (2, 5)])

        # 2) Nonzero v -> native-scale blend ONLY on step 0
        v = np.zeros(16)
        v[0] = 8.0
        r1 = _generate_single_step_intervention(
            torch_mod=torch, model=tm, layers=tm.layers, tokenizer=_ToyTok(),
            stop_ids=(2,), confirmed_bos_id=None, hidden_size=16,
            capture_layer_index=1, modulation_layer_index=1, max_new_tokens=3,
            decode_seed=1, temperature=0.0, top_p=1.0, repetition_penalty=1.0,
            read_v=v, nbar=8.0,
            on_generated_hidden=lambda h, idx, tok: None,
        )
        self.assertAlmostEqual(r1.alpha, float(0.5 * np.tanh(1.0)), places=6)
        self.assertGreater(r1.effective_delta_norm, 1.0)
        self.assertEqual(r1.mod_hook_calls, 1)
        self.assertEqual(r1.changed_values, 16)

    def test_pre_deduct_failure_crash_lock_schema_v1_empty_db_and_noise_persist(self):
        proto = load_protocol()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            home = root / "dev2"

            # 1) Reject schema v1 & empty DB & corrupt DB without resetting
            v1_home = root / "v1"
            v1_home.mkdir()
            c = sqlite3.connect(str(v1_home / "island.sqlite3"))
            c.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value_text TEXT, value_blob BLOB)")
            c.execute("INSERT INTO meta VALUES ('schema_version', '1', NULL)")
            c.commit()
            c.close()
            st_v1 = IslandStore(v1_home)
            with self.assertRaises(CorruptStateError):
                st_v1.open_and_lock()

            empty_home = root / "empty"
            empty_home.mkdir()
            (empty_home / "island.sqlite3").write_bytes(b"")
            with self.assertRaises(CorruptStateError):
                IslandStore(empty_home).open_and_lock()

            # 2) Pre-deduct visible MID-GENERATION from read-only connection!
            observed_mid = {}

            def _mid_check():
                ro = read_status_readonly(home, expected_backend_kind="dev_qwen25_05b")
                observed_mid["budget_remaining"] = ro["budget_remaining"]
                observed_mid["step_count"] = ro["step_count"]
                observed_mid["call_in_flight"] = ro["call_in_flight"]
                observed_mid["failure_halted"] = ro["failure_halted"]
                observed_mid["last_status"] = ro["recent_speeches"][-1]["status"]

            fb = _FakeBackend(mid_call_check=_mid_check)
            store = IslandStore(home)
            store.open_and_lock()
            eng = IslandEngine(store=store, backend=fb, proto=proto, create_new=True, initial_budget=1, max_new_tokens=8, noise_override=False)
            # Two external events of different lengths (3 vs 24 chars): EACH writes M exactly ONCE!
            eng.ingest_event("水杯空", event_id="e1")
            eng.ingest_event("一" * 24, event_id="e2")
            self.assertEqual(eng.assoc_episodes_written, 2)
            # Equal weight per episode (not 24 writes!) and sub-threshold key works with 0 spikes
            self.assertEqual(fb.perceive_tokens_seen, 27)
            eng.set_noise(True)
            for _ in range(1000):
                eng.step_once()
                if eng.generation_calls_total >= 1:
                    break
            self.assertEqual(observed_mid["budget_remaining"], 0)
            self.assertGreater(observed_mid["step_count"], 0)
            self.assertTrue(observed_mid["call_in_flight"])
            self.assertTrue(observed_mid["failure_halted"])
            self.assertEqual(observed_mid["last_status"], "in_flight_incomplete")
            self.assertEqual(eng.budget_remaining, 0)
            self.assertFalse(eng.call_in_flight)
            self.assertFalse(eng.failure_halted)

            # Lock prevents second writer BEFORE loading model
            with self.assertRaises(ConcurrentWriterError):
                cli.main(["--backend", "dev", "--home", str(home), "--steps", "1"])

            # Cross-identity --status refused (readonly, works even while writer open)
            with self.assertRaises(StateMismatchError):
                read_status_readonly(home, expected_backend_kind="formal_yi15_9b_v18")

            # Noise flag persisted across restart
            eng.set_noise(False)
            eng.close()

            # Cross-identity --refill refused (now that writer lock is released)
            with self.assertRaises(StateMismatchError):
                refill_budget_standalone(home, 1, expected_backend_kind="formal_yi15_9b_v18")

            store_r = IslandStore(home)
            store_r.open_and_lock()
            eng_r = IslandEngine(store=store_r, backend=fb, proto=proto, max_new_tokens=8)
            self.assertFalse(eng_r.noise_enabled)
            self.assertEqual(eng_r.budget_remaining, 0)
            eng_r.close()

            # 3) Failure during generation MUST NOT pollute M or SNN, keeps deducted budget, halts without retry
            home_f = root / "fail_case"
            st_f = IslandStore(home_f)
            st_f.open_and_lock()
            fb_f = _FakeBackend(fail_mode="result_failed")
            ef = IslandEngine(store=st_f, backend=fb_f, proto=proto, create_new=True, initial_budget=3, max_new_tokens=8)
            ef.ingest_event("客观事件。")
            m_before_fail = ef.assoc_matrix.copy()
            ep_before = ef.assoc_episodes_written
            for _ in range(1000):
                ef.step_once()
                if ef.failure_halted:
                    break
            self.assertTrue(ef.failure_halted)
            self.assertEqual(ef.budget_remaining, 2)
            self.assertEqual(ef.assoc_episodes_written, ep_before)
            # M only decayed by ASSOC_STEP_DECAY**step_count, never polluted by failed writeback!
            expected_m = m_before_fail * (ASSOC_STEP_DECAY ** ef.step_count)
            np.testing.assert_allclose(ef.assoc_matrix, expected_m, rtol=1e-12, atol=1e-12)
            for _ in range(300):
                ef.step_once()
            self.assertEqual(fb_f.wake_calls, 1)
            ef.close()

            # 4) Simulated crash leaving in_flight_incomplete: restart preserves deducted budget & halts
            home_c = root / "crash_case"
            st_c = IslandStore(home_c)
            st_c.open_and_lock()
            fb_c = _FakeBackend(fail_mode="raise")
            ec = IslandEngine(store=st_c, backend=fb_c, proto=proto, create_new=True, initial_budget=2, max_new_tokens=8)
            # Inject an in_flight snapshot manually and close without clearing
            ec.budget_remaining = 1
            ec.budget_spent = 1
            ec.call_in_flight = True
            ec.failure_halted = True
            ec._persist(event_row={
                "kind": "wake_call", "status": "in_flight_incomplete", "wake_reason": "test",
                "input_source": "pending", "finish_reason": "in_flight", "budget_before": 2, "budget_after": 1,
            })
            ec._in_flight_active = True
            ec.close()  # MUST NOT overwrite in_flight state!
            st_c_ro = read_status_readonly(home_c, expected_backend_kind="dev_qwen25_05b")
            self.assertTrue(st_c_ro["call_in_flight"])
            self.assertTrue(st_c_ro["failure_halted"])
            self.assertEqual(st_c_ro["budget_remaining"], 1)
            self.assertEqual(st_c_ro["recent_speeches"][-1]["status"], "in_flight_incomplete")

    def test_e3_manual_resume_ctrl_c_validation_preload_mismatch_and_trunc_display(self):
        from unittest.mock import patch

        proto = load_protocol()
        # 1) CLI argument validation (no model load, no DB created)
        for bad_argv in (
            ["--steps", "-1"],
            ["--max-new-tokens", "0"],
            ["--max-new-tokens", "257"],
            ["--budget", "-1"],
            ["--threads", "0"],
            ["--threads", "5"],
            ["--refill", "0"],
        ):
            with self.assertRaises(ValueError, msg=str(bad_argv)):
                cli.main(bad_argv)

        # 2) start_island_dev.cmd is pure ASCII and checks missing python
        cmd_text = (ROOT / "start_island_dev.cmd").read_text(encoding="ascii")
        self.assertIn("where python", cmd_text)

        # 3) Truncated trailing U+FFFD display hint never modifies raw stored text
        raw_trunc = "测试文本\ufffd"
        fmt = cli._format_speeches([{
            "seq": 1, "step_at": 1, "status": "called_nonempty",
            "writeback_count": 4, "budget_before": 4, "budget_after": 3,
            "output_text": raw_trunc, "error": "",
        }])
        self.assertIn(raw_trunc, fmt)
        self.assertIn("末尾可能截断", fmt)

        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "e3_ind"

            # 4) Zero external input still allows wakeup & speech; Ctrl+C mid-generation preserves pre-deducted budget
            class _InterruptBackend(_FakeBackend):
                def generate_wake(self, **kwargs):
                    self.wake_calls += 1
                    raise KeyboardInterrupt()

            st = IslandStore(home)
            st.open_and_lock()
            ib = _InterruptBackend()
            eng = IslandEngine(store=st, backend=ib, proto=proto, create_new=True, initial_budget=2, max_new_tokens=16)
            interrupted = False
            for _ in range(1000):
                try:
                    eng.step_once()
                except KeyboardInterrupt:
                    interrupted = True
                    break
            self.assertTrue(interrupted)
            self.assertTrue(eng.was_interrupted_in_flight)
            with self.assertRaises(RuntimeError):
                eng.clear_halt_manual()  # refused while in-flight active!
            eng.close()  # MUST NOT clear in_flight_incomplete!

            ro_after = read_status_readonly(home, expected_backend_kind="dev_qwen25_05b")
            self.assertEqual(ro_after["budget_remaining"], 1)
            self.assertTrue(ro_after["call_in_flight"])
            self.assertTrue(ro_after["failure_halted"])
            self.assertEqual(ro_after["recent_speeches"][-1]["status"], "in_flight_incomplete")

            # 5) Config mismatch on existing archive is rejected BEFORE _build_backend loads weights
            with patch.object(cli, "_build_backend", side_effect=AssertionError("must not load model!")):
                with self.assertRaises(StateMismatchError):
                    cli.main(["--backend", "dev", "--home", str(home), "--max-new-tokens", "32", "--steps", "1"])

            # 6) Restart sees halt, refuses auto-retry, then manual /恢复 (clear_halt_manual) clears flag while keeping cost & original record
            st2 = IslandStore(home)
            st2.open_and_lock()
            fb2 = _FakeBackend()
            eng2 = IslandEngine(store=st2, backend=fb2, proto=proto, max_new_tokens=16)
            self.assertTrue(eng2.failure_halted)
            self.assertFalse(eng2.was_interrupted_in_flight)
            for _ in range(300):
                eng2.step_once()
            self.assertEqual(fb2.wake_calls, 0)  # no auto-retry!
            self.assertTrue(eng2.clear_halt_manual())
            self.assertFalse(eng2.clear_halt_manual())  # idempotent no-op
            self.assertFalse(eng2.failure_halted)
            self.assertFalse(eng2.call_in_flight)
            self.assertEqual(eng2.budget_remaining, 1)  # deducted budget preserved!
            eng2.close()

            ro_resumed = read_status_readonly(home, expected_backend_kind="dev_qwen25_05b")
            self.assertEqual(ro_resumed["recent_speeches"][0]["status"], "in_flight_incomplete")  # original record intact!

            # 7) After manual recovery, next real spike with ZERO external input speaks normally
            st3 = IslandStore(home)
            st3.open_and_lock()
            fb3 = _FakeBackend()
            eng3 = IslandEngine(store=st3, backend=fb3, proto=proto, max_new_tokens=16)
            for _ in range(1000):
                eng3.step_once()
                if eng3.generation_calls_total >= 2:
                    break
            self.assertEqual(fb3.wake_calls, 1)
            self.assertEqual(eng3.budget_remaining, 0)
            eng3.close()

    def test_cuda_backend_isolation_and_no_cpu_fallback(self):
        from unittest.mock import patch
        import torch
        from backends import DevQwenBackend

        self.assertEqual(cli._expected_backend_kind("dev"), "dev_qwen25_05b")
        self.assertEqual(cli._expected_backend_kind("dev-cuda"), "dev_qwen25_05b_cuda")
        self.assertEqual(cli._expected_backend_kind("formal"), "formal_yi15_9b_v18")
        homes = {
            default_home_for_backend("dev"),
            default_home_for_backend("dev-cuda"),
            default_home_for_backend("formal"),
        }
        self.assertEqual(len(homes), 3)

        # CLI rejects CPU device or invalid dtype when --backend dev-cuda
        with self.assertRaises(ValueError):
            cli.main(["--backend", "dev-cuda", "--cuda-device", "cpu", "--steps", "1"])
        with self.assertRaises(SystemExit):
            cli.parse_args(["--backend", "dev-cuda", "--cuda-dtype", "int4"])

        # DevQwenBackend refuses CPU fallback when CUDA unavailable
        snap = discover_complete_qwen_snapshot()
        with patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaises(BackendAssetError):
                DevQwenBackend(snap, device="cuda:0")

        # Mocked CUDA: cuda_allocated_after_load_mb stays out of permanent identity (telemetry only),
        # and cuda_stats() does NOT iterate model.parameters().
        import types
        import transformers

        param_iter_calls = 0

        class _FakeParam:
            def __init__(self):
                self.dtype = torch.bfloat16
                self.device = torch.device("cuda", 0)
                self.requires_grad = False

            def requires_grad_(self, flag):
                self.requires_grad = flag
                return self

        class _FakeLayer:
            pass

        class _FakeModel:
            def __init__(self):
                self.config = types.SimpleNamespace(hidden_size=896, eos_token_id=151645)
                self._p = _FakeParam()

            def to(self, dev):
                self._p.device = torch.device(dev)
                return self

            def eval(self):
                return self

            def parameters(self):
                nonlocal param_iter_calls
                param_iter_calls += 1
                return iter([self._p])

        class _FakeTok:
            bos_token_id = None
            eos_token_id = 151645

            def __len__(self):
                return 151665

            def convert_tokens_to_ids(self, tok):
                return 151645 if tok == "<|im_end|>" else 151643

        alloc_seq = iter([1024.0 * 1024.0 * 101.0, 1024.0 * 1024.0 * 222.0])
        props_obj = types.SimpleNamespace(total_memory=int(8192 * 1024 * 1024))
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "device_count", return_value=1),
            patch.object(torch.cuda, "get_device_name", return_value="Mock RTX 3070"),
            patch.object(torch.cuda, "get_device_properties", return_value=props_obj),
            patch.object(torch.cuda, "memory_allocated", side_effect=lambda dev: next(alloc_seq, 1024.0 * 1024.0 * 333.0)),
            patch.object(torch.cuda, "memory_reserved", return_value=1024.0 * 1024.0 * 444.0),
            patch.object(torch.cuda, "max_memory_allocated", return_value=1024.0 * 1024.0 * 555.0),
            patch.object(transformers.AutoTokenizer, "from_pretrained", return_value=_FakeTok()),
            patch.object(transformers.AutoModelForCausalLM, "from_pretrained", side_effect=lambda *a, **kw: _FakeModel()),
            patch("backends.resolve_transformer_layers", return_value=[_FakeLayer() for _ in range(24)]),
        ):
            b1 = DevQwenBackend(snap, device="cuda:0", cuda_dtype="bfloat16")
            b2 = DevQwenBackend(snap, device="cuda:0", cuda_dtype="bfloat16")
            self.assertEqual(b1.identity(), b2.identity())
            self.assertNotIn("cuda_allocated_after_load_mb", b1.identity())
            self.assertEqual(b1.identity()["cuda_device_name"], "Mock RTX 3070")
            self.assertEqual(b1.identity()["device"], "cuda:0")
            self.assertEqual(b1.identity()["param_dtypes"], ["torch.bfloat16"])
            self.assertEqual(b1.cuda_allocated_after_load_mb, 101.0)
            self.assertEqual(b2.cuda_allocated_after_load_mb, 222.0)

            calls_before_stats = param_iter_calls
            cs = b1.cuda_stats()
            self.assertEqual(param_iter_calls, calls_before_stats)
            self.assertEqual(cs["cuda_allocated_after_load_mb"], 101.0)
            self.assertEqual(cs["param_dtypes"], ["torch.bfloat16"])
            self.assertEqual(cs["cuda_device_name"], "Mock RTX 3070")

    def test_timed_runner_monotonic_pacing_fresh_only_budget_and_failure_seal(self):
        import time
        from unittest.mock import patch
        import run_timed_dev

        # Invalid timed runner args rejected before locking or loading
        for bad in (
            ["--duration-seconds", "0"],
            ["--duration-seconds", "-5"],
            ["--duration-seconds", "nan"],
            ["--duration-seconds", "inf"],
            ["--duration-seconds=-inf"],
            ["--pace-ms", "-1"],
            ["--report-every-seconds", "0"],
            ["--report-every-seconds", "nan"],
            ["--report-every-seconds", "inf"],
            ["--report-every-seconds=-inf"],
            ["--max-new-tokens", "257"],
            ["--backend", "dev-cuda", "--cuda-device", "cpu"],
        ):
            with self.assertRaises(ValueError, msg=str(bad)):
                run_timed_dev.main(bad)

        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "timed_ok"

            def _slow_loader(args, h):
                time.sleep(0.15)  # clock must NOT start during model loading
                return _FakeBackend(backend_kind="dev_qwen25_05b")

            with patch.object(run_timed_dev, "_build_dev_backend", side_effect=_slow_loader):
                rc = run_timed_dev.main([
                    "--backend", "dev",
                    "--home", str(home),
                    "--duration-seconds", "0.35",
                    "--pace-ms", "60",
                    "--report-every-seconds", "0.2",
                    "--budget", "4",
                ])
            self.assertEqual(rc, 0)
            s = json.loads((home / "timed_summary.json").read_text(encoding="utf-8"))
            self.assertFalse(s["is_formal"])
            self.assertEqual(s["stop_reason"], "deadline_reached")
            self.assertGreaterEqual(s["actual_elapsed_monotonic_seconds"], 0.34)
            self.assertLess(s["actual_elapsed_monotonic_seconds"], 1.5)
            # Pacing prevented busy spin (0.35s / 0.06s <= ~7 steps)
            self.assertGreaterEqual(s["counts"]["steps_run"], 3)
            self.assertLessEqual(s["counts"]["steps_run"], 12)
            self.assertEqual(
                s["counts"]["steps_run"],
                s["counts"]["silent_no_spike"] + s["counts"]["spike_steps"],
            )
            self.assertNotIn("spikes_total", s["counts"])
            self.assertEqual(s["budget"]["granted_total"], 4)

            # Tiny positive report_every_seconds must terminate promptly in O(1), no hang or OverflowError
            home_tiny = Path(td) / "timed_tiny_report"
            with patch.object(run_timed_dev, "_build_dev_backend", return_value=_FakeBackend(backend_kind="dev_qwen25_05b")):
                rc_t = run_timed_dev.main([
                    "--backend", "dev",
                    "--home", str(home_tiny),
                    "--duration-seconds", "0.15",
                    "--pace-ms", "50",
                    "--report-every-seconds", "1e-300",
                    "--budget", "4",
                ])
            self.assertEqual(rc_t, 0)
            st_tiny = json.loads((home_tiny / "timed_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(st_tiny["stop_reason"], "deadline_reached")
            self.assertLess(st_tiny["actual_elapsed_monotonic_seconds"], 1.5)

            # Initial event failure after timer start seals summary and exits non-zero immediately
            home_init_fail = Path(td) / "timed_init_fail"
            with patch.object(run_timed_dev, "_build_dev_backend", return_value=_FakeBackend(backend_kind="dev_qwen25_05b")):
                rc_if = run_timed_dev.main([
                    "--backend", "dev",
                    "--home", str(home_init_fail),
                    "--duration-seconds", "5.0",
                    "--pace-ms", "50",
                    "--event", "",
                ])
            self.assertEqual(rc_if, 1)
            sif = json.loads((home_init_fail / "timed_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(sif["stop_reason"], "runtime_failure_halted")
            self.assertEqual(sif["counts"]["failed"], 1)
            self.assertEqual(sif["counts"]["steps_run"], 0)
            self.assertIn("initial_event_failed", sif["error_detail"])
            self.assertLess(sif["actual_elapsed_monotonic_seconds"], 1.5)

            # Silent steps must NOT call cuda_stats() on every step; telemetry stays out of model_identity
            home_c = Path(td) / "timed_cuda_stub"
            stats_calls = 0

            class _FakeCudaBackend(_FakeBackend):
                def __init__(self):
                    super().__init__(backend_kind="dev_qwen25_05b_cuda")
                    self.cuda_allocated_after_load_mb = 123.45

                def identity(self):
                    d = super().identity()
                    d.update({
                        "device": "cuda:0",
                        "param_dtypes": ["torch.bfloat16"],
                        "cuda_device_name": "Mock RTX 3070",
                        "cuda_total_mem_mb": 8192.0,
                    })
                    return d

                def cuda_stats(self):
                    nonlocal stats_calls
                    stats_calls += 1
                    return {
                        "device": "cuda:0",
                        "param_dtypes": ["torch.bfloat16"],
                        "cuda_device_name": "Mock RTX 3070",
                        "cuda_allocated_after_load_mb": 123.45,
                        "memory_allocated_mb": 125.0,
                        "memory_reserved_mb": 256.0,
                        "max_memory_allocated_mb": 180.0,
                    }

            with patch.object(run_timed_dev, "_build_dev_backend", return_value=_FakeCudaBackend()):
                rc_c = run_timed_dev.main([
                    "--backend", "dev-cuda",
                    "--home", str(home_c),
                    "--duration-seconds", "0.25",
                    "--pace-ms", "40",
                    "--budget", "4",
                ])
            self.assertEqual(rc_c, 0)
            sc = json.loads((home_c / "timed_summary.json").read_text(encoding="utf-8"))
            self.assertNotIn("cuda_allocated_after_load_mb", sc["model_identity"])
            self.assertEqual(sc["cuda_telemetry"]["cuda_allocated_after_load_mb"], 123.45)
            # Only spike_steps + 1 final call (never called on silent_no_spike steps)
            self.assertEqual(stats_calls, sc["counts"]["spike_steps"] + 1)

            # Reusing existing timed archive is strictly refused
            with self.assertRaises(ArchiveExistsError):
                run_timed_dev.main(["--backend", "dev", "--home", str(home), "--duration-seconds", "0.2"])

            # Failure stops cleanly without retry loop and preserves deducted budget
            home_f = Path(td) / "timed_fail"
            fb_f = _FakeBackend(backend_kind="dev_qwen25_05b", fail_mode="result_failed")
            with patch.object(run_timed_dev, "_build_dev_backend", return_value=fb_f):
                rc_f = run_timed_dev.main([
                    "--backend", "dev",
                    "--home", str(home_f),
                    "--duration-seconds", "5.0",
                    "--pace-ms", "0",
                    "--budget", "4",
                ])
            self.assertEqual(rc_f, 1)
            self.assertEqual(fb_f.wake_calls, 1)
            sf = json.loads((home_f / "timed_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(sf["stop_reason"], "runtime_failure_halted")
            self.assertEqual(sf["counts"]["failed"], 1)
            self.assertEqual(sf["budget"]["remaining"], 3)
            self.assertTrue(sf["failure_halted"])

    def test_public_dir_hygiene(self):
        forbidden = [
            re.compile("ZB02-" + r"R14-\d{8}"),
            re.compile("ZB02-" + r"COMM-\d{8}"),
            re.compile(r"\.local_" + r"r14_runtime"),
            re.compile("island_dev_" + r"e[12]"),
            re.compile("D:" + r"[/\\]project", re.IGNORECASE),
            re.compile("C:" + r"[/\\]Users", re.IGNORECASE),
        ]
        for p in ROOT.rglob("*"):
            if not p.is_file():
                continue
            self.assertNotIn(p.suffix.lower(), (".safetensors", ".bin", ".pt", ".pth", ".sqlite3"))
            if p.suffix.lower() not in (".py", ".md", ".cmd", ".json", ".txt"):
                continue
            txt = p.read_text(encoding="utf-8")
            for pat in forbidden:
                self.assertIsNone(pat.search(txt), f"forbidden pattern {pat.pattern} in {p.relative_to(ROOT)}")


if __name__ == "__main__":
    unittest.main()
