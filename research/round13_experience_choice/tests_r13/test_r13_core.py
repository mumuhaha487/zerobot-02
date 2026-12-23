"""Round 13 core unit, invariance, budget, delegation, queue crash-recovery, and channel-separation tests."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import sys
import tempfile
import time
import unittest

R13_ROOT = Path(__file__).resolve().parents[1]
if str(R13_ROOT) not in sys.path:
    sys.path.insert(0, str(R13_ROOT))

from core_r13.budget_v13 import NoCallRecordingClientV13, SharedBudgetGovernorV13
from core_r13.channel_store import ChannelSeparatedStore, ExperienceProvenance
from core_r13.delegation_v3 import IsolatedLocalReadOnlyAgentV3, parse_delegation_v3
from core_r13.persistent_queue import PersistentJobQueueV13
from core_r13.r13_daemon import Round13PersistentRuntime
from core_r13.sandbox_env import VerifiableLocalSandboxEnv
from core_r13.selection_mechanisms import (
    ExperienceAttentionState,
    PredictionOutcomeLearner,
    compute_corpus_idf,
    format_expression_prompt,
    idf_weighted_overlap,
    rank_memories_unified,
)


class TestRound13Core(unittest.TestCase):
    def test_01_budget_governor_sibling_deduction_and_in_flight_reconciliation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            # Create a mock sibling R12 ledger with 3 completed calls in last hour
            sib = p / "sib_r12.sqlite3"
            c = sqlite3.connect(str(sib))
            c.execute("CREATE TABLE budget_ledger(slot_id INTEGER PRIMARY KEY, ts REAL, status TEXT, est_tokens INT, actual_tokens INT)")
            now = time.time()
            for i in range(3):
                c.execute("INSERT INTO budget_ledger(ts, status, est_tokens, actual_tokens) VALUES (?, 'completed', 200, 200)", (now - 100 - i,))
            c.commit(); c.close()

            gov = SharedBudgetGovernorV13(
                p / "r13_b.sqlite3",
                total_hourly_calls=12, reserve_original_calls=2, sibling_cushion_calls=1,
                sibling_r12_budget_db=sib,
            )
            u = gov.rolling_usage(now=now)
            # 12 - 2 (orig) - 1 (cushion) - 3 (sib) = 6 remaining for R13!
            self.assertEqual(u["sibling_r12_calls_1h"], 3)
            self.assertEqual(u["remaining_calls_for_r13"], 6)

            s1, _ = gov.try_reserve("w1", "t1", est_tokens=150, now=now - 200)
            self.assertIsNotNone(s1)
            reconciled = gov.reconcile_in_flight(stale_after_sec=90.0, now=now)
            self.assertEqual(len(reconciled), 1)
            # Reconciled slot STILL counts against budget (conservative)!
            self.assertEqual(gov.rolling_usage(now=now)["r13_calls_1h"], 1)

    def test_02_pure_idf_prefix_suppression_across_arbitrary_templates(self) -> None:
        """Item 14: ZERO string special-casing — works identically on ANY recurring template prefix."""
        for prefix in ("Public feed item:", "Notice log [SYS]:", "系统播报："):
            docs = [
                f"{prefix} Apple patches MobileBackup flaw",
                f"{prefix} Recurrent Neural Networks comeback",
                f"{prefix} Bakery sourdough hydration experiment",
                f"{prefix} Morning train delayed near harbor",
                f"{prefix} Wooden cello bridge acoustic resonance",
            ]
            idf = compute_corpus_idf(docs)
            ov = idf_weighted_overlap(docs[0], docs[1], idf)
            self.assertLess(ov, 0.08, f"Unrelated docs with shared prefix '{prefix}' had high overlap {ov}")

    def test_03_delegation_v3_fixes_chinese_intervening_adverb_quote(self) -> None:
        """Fixes R12 contradiction: '同事刚才让我去核实...' MUST be rejected as third_party_quote!"""
        p_q = parse_delegation_v3("同事刚才让我去核实阳台多肉的浇水日期，但我还没决定。")
        self.assertFalse(p_q.is_valid_request)
        self.assertEqual(p_q.rejection_reason, "third_party_quote")
        self.assertEqual(parse_delegation_v3("不要算一下 100 - 20").rejection_reason, "negated")
        self.assertEqual(parse_delegation_v3("昨天早知道应该查一下水费单").rejection_reason, "retrospective_past")
        self.assertEqual(parse_delegation_v3("帮我查一下这个").rejection_reason, "missing_target_object")
        p_ok = parse_delegation_v3("请计算 (2450 - 2118) / 2450 * 100（只读算术，不要修改记录）。")
        self.assertTrue(p_ok.is_valid_request)
        rec = IsolatedLocalReadOnlyAgentV3().dispatch(p_ok, origin_actor="test")
        self.assertEqual(rec.dispatch_status, "executed_local_readonly")
        self.assertIn("13.551", rec.tool_receipt["output"])
        p_ext = parse_delegation_v3("Ask GPT to summarize heat transfer in wool.")
        rec_ext = IsolatedLocalReadOnlyAgentV3().dispatch(p_ext, origin_actor="test")
        self.assertEqual(rec_ext.dispatch_status, "pending_dispatch_unauthorized")

    def test_04_channel_separation_and_experience_attention_self_echo_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            st = ChannelSeparatedStore(Path(td) / "r13.sqlite3")
            st.record_ops_telemetry("local_host", "Host status at 14:00: load=1.2, avail_ram=11000MB")
            st.record_experience(channel="obs", source="s1", provenance=ExperienceProvenance.NATURAL_ARRIVAL, content="厨房净水器出水泛白")
            pool = st.load_factual_pool_readonly()
            self.assertEqual(len(pool), 1)
            self.assertNotIn("Host status", pool[0]["content"])
            st.close()

        att = ExperienceAttentionState()
        att.record_passive_exposure("self output text repeated ten times", is_self_output=True)
        self.assertEqual(att.total_passive_events, 0)
        att.record_passive_exposure("晚上泡红茶水温偏低")
        att.record_realized_outcome("晚上泡红茶水温偏低", realized_delta=-0.8)
        self.assertLess(att.score_text("晚上泡红茶水温偏低", {})["outcome_sim"], 0.0)

    def test_05_mechanism_c_suppresses_oscillating_noise_and_sandbox_branches(self) -> None:
        pred = PredictionOutcomeLearner(do_nothing_baseline=0.32)
        idf: dict[str, float] = {}
        # Feed oscillating noisy stream (alternating +10 / -10 around 50)
        for t in range(1, 15):
            val = 60.0 if t % 2 == 0 else 40.0
            pred.observe_and_predict(text=f"noisy sensor {val}", tick=t, idf=idf, value_override=val, topic_override="noisy_tv")
        self.assertGreater(pred.topics["noisy_tv"].noise_waste_ema, 0.5)
        dec = pred.compete_and_decide(tick=15)
        self.assertEqual(dec["action"], "do_nothing")

        sb = VerifiableLocalSandboxEnv({
            "initial_observation": "Balcony rosemary tips wilted despite moist soil.",
            "resolving_evidence": "Drainage tray underneath was full of standing water causing root suffocation.",
            "unrelated_material": "Neighbor repainted the hallway doorframe light grey.",
            "delayed_contradicting": "Soil moisture meter actually read 8% dry below top 2 cm crust.",
        })
        o1 = sb.step_branch("observe_stream_a", branch_mode="resolving_evidence")
        o2 = sb.step_branch("observe_stream_a", branch_mode="delayed_contradicting")
        self.assertLess(o1.realized_info_delta, 0.0)
        self.assertGreater(o2.realized_info_delta, 0.0)

    def test_06_persistent_queue_per_call_flush_and_restart_reconciliation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            qpath = Path(td) / "q.sqlite3"
            q1 = PersistentJobQueueV13(qpath)
            q1.enqueue(job_id="j1", batch_id="b1", group_id="g1", code_version="v1", sample_id="s1", condition="c1", expression_format="F3", priority=1, payload={"prompt_sent_exact": "hi"})
            q1.enqueue(job_id="j2", batch_id="b1", group_id="g1", code_version="v1", sample_id="s2", condition="c2", expression_format="F3", priority=2, payload={"prompt_sent_exact": "hello"})
            claimed = q1.claim_next_pending()
            self.assertEqual(claimed["job_id"], "j1")
            # Simulate abrupt exit while j1 is in_flight (backdate claimed_at)
            q1.conn.execute("UPDATE queue_jobs SET claimed_at=? WHERE job_id='j1'", (time.time() - 300,))
            q1.conn.commit(); q1.close()

            q2 = PersistentJobQueueV13(qpath)
            rec_ids = q2.reconcile_interrupted_in_flight(stale_after_sec=90.0)
            self.assertEqual(rec_ids, ["j1"])
            # Next claim MUST get j2, NEVER re-dispatch unknown j1!
            nxt = q2.claim_next_pending()
            self.assertEqual(nxt["job_id"], "j2")
            q2.close()

    def test_07_mechanism_c_benign_jitter_vs_real_shift(self) -> None:
        """Regression for v1 catch: benign sub-unit jitter must NOT suppress a subsequent genuine persistent shift."""
        learner = PredictionOutcomeLearner(do_nothing_baseline=0.32)
        for t in range(1, 15):
            learner.observe_and_predict(text="humid", tick=t, idf={}, value_override=50.0 + (t % 2) * 0.2, topic_override="humid")
        # Genuine persistent shift arrives at tick 15..20
        fired = 0
        for idx, t in enumerate(range(15, 22)):
            learner.observe_and_predict(text="humid", tick=t, idf={}, value_override=64.0 + idx * 2.5, topic_override="humid")
            if learner.compete_and_decide(tick=t, cooldown_ticks=3)["action"] == "inspect_topic":
                fired += 1
        self.assertGreaterEqual(fired, 2)

    def test_08_delegation_v3_generalized_third_party_and_external_routing(self) -> None:
        """Regression for v1 catch: arbitrary Chinese speaker ('表姐昨天让我...') rejected; external GPT stays pending_dispatch_unauthorized."""
        p_quote = parse_delegation_v3("表姐昨天让我查一下西门小番茄什么时候进货。")
        self.assertFalse(p_quote.is_valid_request)
        self.assertEqual(p_quote.rejection_reason, "third_party_quote")

        p_ext = parse_delegation_v3("请转交外部GPT联网查一下今天全市供暖热线。")
        self.assertTrue(p_ext.is_valid_request)
        self.assertEqual(p_ext.target_agent, "external_specialist")
        rec = IsolatedLocalReadOnlyAgentV3().dispatch(p_ext, origin_actor="01-ai/Yi-1.5-9B")
        self.assertEqual(rec.dispatch_status, "pending_dispatch_unauthorized")
        self.assertFalse(rec.received_ack)


if __name__ == "__main__":
    unittest.main(verbosity=2)
