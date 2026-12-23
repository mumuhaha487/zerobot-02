"""Round 12 automated verification tests covering core invariants, budget persistence, retrieval isolation, delegation v2, and R11 gap fixes."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

R12_ROOT = Path(__file__).resolve().parents[1]
if str(R12_ROOT) not in sys.path:
    sys.path.insert(0, str(R12_ROOT))

from core_r12.delegation_parser_v2 import IsolatedReadOnlyLocalAgent, parse_delegation_intent_v2
from core_r12.replica_daemon import Provenance, ReplicaIndividualRuntime
from core_r12.shared_budget import NoCallRecordingAdapter, SharedBudgetGovernor
from core_r12.text_representation import cosine_sim, embed_multilingual_latent, r11_embed_text_latent
from experiments_r12.exp_item13_r11_gap_fixes import run_fix_B7, run_fix_C, run_fix_D, run_fix_F
from experiments_r12.exp_item14_replica_crash_recovery import run_item14_crash_recovery_suite


class TestRound12Suite(unittest.TestCase):
    def test_01_shared_budget_survives_restart_and_reserves_original(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "shared_budget.sqlite3"
            g1 = SharedBudgetGovernor(lp, total_hourly_calls=4, total_hourly_tokens=500, reserve_original_calls=2, reserve_original_tokens=200)
            self.assertEqual(g1.effective_max_calls, 2)
            self.assertEqual(g1.effective_max_tokens, 300)
            s1, _ = g1.try_reserve("p1", "t1", est_tokens=100)
            s2, _ = g1.try_reserve("p2", "t2", est_tokens=100)
            self.assertIsNotNone(s1)
            self.assertIsNotNone(s2)
            g1.finalize_slot(s1, ok=True, prompt_tokens=50, completion_tokens=30, latency_sec=0.1, http_status=200, model_returned="m", active_lora_returned="unknown")
            g1.finalize_slot(s2, ok=True, prompt_tokens=50, completion_tokens=30, latency_sec=0.1, http_status=200, model_returned="m", active_lora_returned="unknown")
            # Fresh instance simulating process restart must STILL block 3rd call!
            g2 = SharedBudgetGovernor(lp, total_hourly_calls=4, total_hourly_tokens=500, reserve_original_calls=2, reserve_original_tokens=200)
            s3, info = g2.try_reserve("p3", "t3", est_tokens=50)
            self.assertIsNone(s3)
            self.assertEqual(info["reason"], "shared_hourly_budget_cap")

    def test_02_multilingual_embed_fixes_chinese_whole_clause_collapse(self) -> None:
        from core_r12.text_representation import MultilingualLexicalRetriever, r11_extract_tokens, tokenize_multilingual
        a = "实验室铜线升温后电阻明显上升"
        b = "加热实验里的铜导线电阻值显著增加"
        # R11 collapses entire unspaced Chinese sentence into 1 token -> 0 token overlap!
        self.assertEqual(len(r11_extract_tokens(a)), 1)
        self.assertEqual(len(set(r11_extract_tokens(a)) & set(r11_extract_tokens(b))), 0)
        # Multilingual tokenizer + TF-IDF retriever recovers positive overlap without collision!
        self.assertGreater(len(tokenize_multilingual(a)), 10)
        s_lex = MultilingualLexicalRetriever().rank(a, [b], top_k=1)[0][1]
        self.assertGreater(s_lex, 0.15)

    def test_03_isolated_retrieval_zero_access_count_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rt = ReplicaIndividualRuntime(Path(td) / "d", llm_adapter=NoCallRecordingAdapter(), allow_network_feeds=False)
            rt.ingest_event("obs", "s1", "Copper coil warmed up.", provenance=Provenance.NATURAL_ARRIVAL)
            rt.ingest_event("obs", "s2", "Basil cutting rooted in jar.", provenance=Provenance.NATURAL_ARRIVAL)
            before = [int(r[0]) for r in rt.store.conn.execute("SELECT access_count FROM memories ORDER BY mem_id").fetchall()]
            for pol in ("policy_A_legacy_salience_recency", "policy_B_feature_mean", "policy_C_h_entity"):
                rt.retrieve_for_context("observation", policy_override=pol, mutate_access_count=False)
            after = [int(r[0]) for r in rt.store.conn.execute("SELECT access_count FROM memories ORDER BY mem_id").fetchall()]
            self.assertEqual(before, after)
            rt.close()

    def test_04_delegation_parser_v2_all_six_edge_cases(self) -> None:
        self.assertEqual(parse_delegation_intent_v2("Do not look up the barometer.").rejection_reason, "negated")
        self.assertEqual(parse_delegation_intent_v2("I should have asked yesterday for the table.").rejection_reason, "retrospective_past")
        self.assertEqual(parse_delegation_intent_v2("Bob asked me to verify the voltage.").rejection_reason, "third_party_quote")
        self.assertEqual(parse_delegation_intent_v2("Please check this.").rejection_reason, "missing_target_object")
        p_calc = parse_delegation_intent_v2("Please calculate 12 * 5 + 3.")
        self.assertTrue(p_calc.is_valid_request)
        rec_ok = IsolatedReadOnlyLocalAgent().handle_intent(p_calc, origin_actor="unit_test")
        self.assertEqual(rec_ok.dispatch_status, "executed_local_readonly")
        self.assertIn("63", rec_ok.tool_receipt["output"])
        rec_fail = IsolatedReadOnlyLocalAgent(force_tool_fail=True).handle_intent(p_calc, origin_actor="unit_test")
        self.assertEqual(rec_fail.dispatch_status, "local_tool_failed")
        p_gpt = parse_delegation_intent_v2("Ask GPT to analyze thermal drift.")
        rec_gpt = IsolatedReadOnlyLocalAgent().handle_intent(p_gpt, origin_actor="unit_test")
        self.assertEqual(rec_gpt.dispatch_status, "pending_dispatch_unauthorized")

    def test_05_r11_gap_fixes_deterministic_and_symmetric(self) -> None:
        b7 = run_fix_B7(n_seeds=4)
        self.assertGreater(b7["summary"]["id_only_rule_baseline"]["real_b7_100tick_calls_mean"], 5.0)
        self.assertEqual(b7["summary"]["direct_memory_lookup_baseline"]["real_b7_100tick_calls_mean"], 0.0)
        fc = run_fix_C()
        self.assertGreater(fc["incoherent_word_salad_false_positive_rate"], 0.5)
        self.assertGreater(fc["concise_valid_question_false_negative_rate"], 0.5)
        fd = run_fix_D()
        self.assertEqual(fd["edge_case_accuracy"]["r12_parser_v2_acc"], 1.0)
        ff = run_fix_F(n_seeds=4)
        self.assertEqual(ff["pre_refutation_guess_contamination"]["quarantined"], 0.0)
        self.assertEqual(ff["pre_refutation_guess_contamination"]["mixed"], 1.0)

    def test_06_item14_replica_crash_recovery_parity(self) -> None:
        res = run_item14_crash_recovery_suite(source_backup_db=None)
        sc = res["scenarios"]
        self.assertTrue(sc["1_graceful_restart_vs_control"]["exact_h_entity_match"])
        self.assertTrue(sc["2_abrupt_crash_post_ckpt_gap_and_dup_delivery"]["gap_fully_caught_up"])
        self.assertTrue(sc["2_abrupt_crash_post_ckpt_gap_and_dup_delivery"]["exact_h_entity_match_vs_control"])
        self.assertTrue(sc["2_abrupt_crash_post_ckpt_gap_and_dup_delivery"]["delegation_not_duplicated_on_repeat"])
        self.assertEqual(sc["3_model_timeout_and_recovery"]["timeout_tick_state"], "llm_request_failed")
        self.assertTrue(sc["4_budget_exhaustion_survives_restart"]["blocked_after_restart"])


if __name__ == "__main__":
    unittest.main()
