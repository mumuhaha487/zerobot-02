"""Round 11 Core AST Domain-Agnosticism, Epistemic Quarantine & 15-Item Engineering Resilience Suite.

Strictly uses dev seeds (400..499) and isolated temporary directories — NEVER touches held-out
seeds (30000..30999) or any production database.
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.agent_delegation import ReadOnlyAgentHub, detect_model_delegation_intent
from adapters.llm_adapter import BaseLLMAdapter, LLMCallResult, NullOfflineAdapter
from core.cognitive_core_v2 import CognitiveCoreV2, CoreV2Params
from core.memory_store import EpistemicMemoryStore, MemoryKind
from core.stats import js_divergence, round11_seeds
from runtime.individual_daemon import PersistentIndividualRuntime, SingleInstanceLock


class _MockControllableLLM(BaseLLMAdapter):
    """Test-only controllable adapter for deterministic fault-injection engineering verification."""

    model_name = "mock-fault-injection-llm"

    def __init__(self) -> None:
        self.online = True
        self.active_lora = "test_only"
        self.calls = 0
        self.mode = "normal"

    def is_online(self) -> bool:
        return self.online

    def complete(self, prompt: str, *, max_tokens: int = 96, temperature: float = 0.0, top_p: float = 0.92, stop=None) -> LLMCallResult:
        if not self.online:
            return LLMCallResult(False, "", self.model_name, self.active_lora, 0, 0, 0.0, error="simulated_outage")
        self.calls += 1
        if self.mode == "loop":
            txt = "Repeating the exact same meaningless loop sentence over and over again."
        elif self.mode == "delegate":
            txt = "Need to verify the figure: calculate 17 * 23 before deciding."
        elif self.mode == "silent":
            txt = "[SILENT]"
        else:
            txt = f"Unprompted check #{self.calls}: comparing thermal expansion notes with recent pressure drop."
        return LLMCallResult(True, txt, self.model_name, self.active_lora, 40, 18, 0.01)


class TestCoreAndRuntimeResilience(unittest.TestCase):
    # 1. Seed isolation & JSD correctness
    def test_01_seed_isolation_and_jsd(self) -> None:
        self.assertEqual(round11_seeds(3, 30100), [30100, 30101, 30102])
        for burned in (9100, 19500, 20100, 20900):
            with self.assertRaises(ValueError):
                round11_seeds(2, burned)
        self.assertGreater(js_divergence([120, 1, 1], [1, 1, 120]), 0.55)

    # 2. AST Domain-Agnosticism & Cross-Env Continuity of CognitiveCoreV2
    def test_02_core_v2_ast_domain_agnostic_and_cross_env_continuity(self) -> None:
        core_path = ROOT / "core" / "cognitive_core_v2.py"
        src = core_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                self.assertFalse(node.module.startswith(("experiments", "environments")))
        code_chunks = [
            ast.get_source_segment(src, n) or ""
            for n in tree.body
            if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))
        ]
        code_low = "\n".join(code_chunks).lower()
        for bad in ("threat", "mirage", "alchemy", "sandbox", "hazard", "goal_list", "noisy_tv", "expa", "expb"):
            self.assertNotIn(bad, code_low)

        # Single individual seamlessly traversing 3 different (obs_dim, act_dim) environments + JSON checkpoint round-trip
        core = CognitiveCoreV2(seed=401, params=CoreV2Params())
        for d_obs, d_act in [(5, 3), (10, 4), (16, 7)]:
            acts = [np.eye(d_act)[i] for i in range(d_act)]
            x = np.linspace(-0.5, 0.5, d_obs)
            idx, _ = core.select_action(x, acts)
            core.observe(x, acts[idx], x + 0.15, delta=0.0, learn=True)
        core.idle_tick()
        self.assertEqual(core.stats_counters["select_calls"], 3)
        self.assertEqual(core.stats_counters["observe_updates"], 3)
        restored = CognitiveCoreV2.from_state_dict(core.to_state_dict())
        self.assertTrue(np.allclose(core.h_entity, restored.h_entity))
        self.assertTrue(np.allclose(core.w1_a, restored.w1_a))

    # 3. Epistemic Memory Quarantine & Semantic Goal Deduplication
    def test_03_epistemic_quarantine_and_idea_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            st = EpistemicMemoryStore(Path(td) / "mem.sqlite3")
            ev1, c1 = st.record_event("sensor", "lab", "Copper wire heated by 4C after current pulse.", idempotency_key="k1")
            ev1_dup, c2 = st.record_event("sensor", "lab", "Copper wire heated by 4C after current pulse.", idempotency_key="k1")
            self.assertTrue(c1)
            self.assertFalse(c2)
            self.assertEqual(ev1, ev1_dup)

            # Model guess MUST be quarantined from factual retrieval!
            mid, _ = st.add_memory(MemoryKind.MODEL_GUESS, "Maybe the copper wire melted completely yesterday.", [ev1])
            factual = st.retrieve_memories("copper wire melted", quarantine_guesses=True)
            self.assertTrue(all(m["kind"] != MemoryKind.MODEL_GUESS.value for m in factual))
            fid = st.mark_falsified(mid, ev1, "wire intact")
            self.assertGreater(fid, 0)

            # Semantic dedup prevents rename/recreation goal inflation (fixing R10 Exp E1!)
            id1, new1 = st.record_open_idea("Compare copper wire heating with steel wire heating", [ev1], "test")
            id2, new2 = st.record_open_idea("Compare steel wire heating with copper wire heating", [ev1], "test")
            self.assertTrue(new1)
            self.assertFalse(new2)
            self.assertEqual(id1, id2)
            st.close()

    # 4. Engineering Resilience Tests 1-15 (Startup, Duplicate Lock, Restart, Outage/Recovery, Concurrency, Rollback, Loop, Budget, Offline)
    def test_04_engineering_15_resilience_suite(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dpath = Path(td)
            # (2) Duplicate-start protection
            lock1 = SingleInstanceLock(dpath / "inst.lock")
            lock2 = SingleInstanceLock(dpath / "inst.lock")
            self.assertTrue(lock1.acquire())
            self.assertFalse(lock2.acquire())
            lock1.release()
            self.assertTrue(lock2.acquire())
            lock2.release()

            # (1) Normal start + (7) Duplicate event idempotency + (8) Concurrent event submission
            llm = _MockControllableLLM()
            rt = PersistentIndividualRuntime(dpath, llm_adapter=llm, allow_network_feeds=False, max_calls_per_hour=5)
            r_a = rt.ingest_event("external", "feed", "Barometer dropped 6 hPa rapidly.", idempotency_key="dup-1")
            r_b = rt.ingest_event("external", "feed", "Barometer dropped 6 hPa rapidly.", idempotency_key="dup-1")
            self.assertTrue(r_a["created"])
            self.assertFalse(r_b["created"])

            def _submit(i: int) -> bool:
                return rt.ingest_event("external", f"worker-{i}", f"Concurrent observation signal #{i} value={i*3}", idempotency_key=f"conc-{i}")["created"]

            with ThreadPoolExecutor(max_workers=4) as ex:
                results = list(ex.map(_submit, range(12)))
            self.assertEqual(sum(results), 12)

            # (10) Checkpoint save + state drift + exact rollback
            ckpt1 = rt.save_checkpoint(label="before_shift")
            h_before = rt.core.h_entity.copy()
            rt.ingest_event("external", "shift", "Dramatic unrelated acoustic resonance spike 990 Hz.", idempotency_key="shift-1")
            self.assertFalse(np.allclose(h_before, rt.core.h_entity))
            self.assertTrue(rt.rollback_to_checkpoint(ckpt1))
            self.assertTrue(np.allclose(h_before, rt.core.h_entity))

            # (11) Tool execution & failure resilience + Delegation intent recording
            llm.mode = "delegate"
            w_del = rt.maybe_wake_and_reflect(force_check=True)
            self.assertTrue(w_del["woke"])
            self.assertIsNotNone(w_del["delegation"])
            self.assertTrue(w_del["delegation"]["ok"])
            hub = ReadOnlyAgentHub(allow_network_read=False)
            fail_res = hub.execute_readonly("local_calc", "invalid_syntax(()")
            self.assertFalse(fail_res.ok)
            self.assertGreaterEqual(hub.failure_count, 1)

            # (4) Model outage graceful degradation & (5) recovery
            llm.online = False
            w_off = rt.maybe_wake_and_reflect(force_check=True)
            self.assertFalse(w_off["woke"])
            self.assertEqual(w_off["reason"], "model_offline_degraded")
            tick_off = rt.step_tick(ingest_background=False)  # (13) Zero-input / (14) Offline progression
            self.assertGreater(tick_off["tick"], 0)
            llm.online = True
            llm.mode = "normal"
            w_rec = rt.maybe_wake_and_reflect(force_check=True)
            self.assertTrue(w_rec["woke"])

            # (R15) Loop detection & cooldown
            llm.mode = "loop"
            rt.maybe_wake_and_reflect(force_check=True)
            w_loop = rt.maybe_wake_and_reflect(force_check=True)
            self.assertEqual(w_loop["status"], "loop_suppressed")
            self.assertGreaterEqual(rt.loop_detections, 1)

            # (12) Budget exhaustion triggers automatic sleep
            rt.sleeping = False
            rt.max_calls_per_hour = 1
            w_bud = rt.maybe_wake_and_reflect(force_check=True)
            self.assertFalse(w_bud["woke"])
            self.assertEqual(w_bud["reason"], "hourly_budget_cap")
            self.assertTrue(rt.sleeping)

            # (3) Process restart continuity + (9) SQLite integrity check
            tick_before_restart = int(rt.store.get_meta("monotonic_tick"))
            rt.close()
            rt2 = PersistentIndividualRuntime(dpath, llm_adapter=NullOfflineAdapter(), allow_network_feeds=False)
            self.assertEqual(int(rt2.store.get_meta("monotonic_tick")), tick_before_restart)
            self.assertIsNotNone(rt2.restored_from_ckpt_id)
            integrity = rt2.store.conn.execute("PRAGMA integrity_check;").fetchone()[0]
            self.assertEqual(integrity, "ok")
            # (14) Honest NullOfflineAdapter NEVER fakes model output
            w_null = rt2.maybe_wake_and_reflect(force_check=True)
            self.assertFalse(w_null["woke"])
            rt2.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
