"""Unit tests for Decontaminated Open Research Package (`open_v2_r14`).

Specifically validates ALL mechanism-level fixes for the 7 reproduced contamination defects
using brand-new unseen inputs (ZERO sample-specific regex patches!).
"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from open_v2_r14.decontaminated_mechanisms import (
    AssociativeMemoryWeightsCore,
    LeakyIntegrateFireSNNCore,
    ObjectiveEpisode,
    PredictiveCodingRNNCore,
    PureUtteranceHebbianGraph,
    PureUtteranceHopfieldCore,
    parse_explicit_protocol_call,
)
from open_v2_r14.t4_audited_client import NEUTRAL_BOUNDARY_STATEMENT, build_pure_open_prompt


class TestDecontaminatedOpenV2(unittest.TestCase):
    def test_pure_thought_hopfield_and_hebbian_pass_library_book_falsification(self) -> None:
        """Problem 3 / Control #8: Replacing ONLY the model's utterance with an unrelated thought
        ('昨晚图书馆的书是谁拿走的？') MUST drop recall of the original scene to ZERO!"""
        e1 = ObjectiveEpisode("e1", 1, "s", "灯塔雾号压缩机昨夜已切断电源并排空储气罐。")
        e2 = ObjectiveEpisode("e2", 2, "s", "今早灯塔雾号压缩机压力表却升至六帕并间歇鸣响。")
        e3 = ObjectiveEpisode("e3", 3, "s", "码头候船室上午新换了三把木质长凳。")

        for core_cls in (PureUtteranceHopfieldCore, PureUtteranceHebbianGraph):
            core = core_cls()
            for ep in (e1, e2, e3):
                core.ingest(ep)

            # 1. Genuine model thought about the foghorn compressor -> recalls e1/e2!
            if isinstance(core, PureUtteranceHopfieldCore):
                core.store_thought_vector_only("灯塔雾号压缩机都断电排空了，压力表为什么还会升到六帕？")
            else:
                core.store_thought_cue_only("灯塔雾号压缩机都断电排空了，压力表为什么还会升到六帕？")
            rec_ok = core.recall_quiet(top_k=2)
            self.assertTrue(any(e.ep_id in ("e1", "e2") for e in rec_ok["recalled"]))

            # 2. Replace ONLY model utterance with completely unrelated library-book thought -> MUST recall NOTHING!
            if isinstance(core, PureUtteranceHopfieldCore):
                core.store_thought_vector_only("昨晚图书馆的书是谁拿走的？")
            else:
                core.store_thought_cue_only("昨晚图书馆的书是谁拿走的？")
            rec_unrel = core.recall_quiet(top_k=2)
            self.assertEqual(rec_unrel["recalled"], [], f"{core_cls.__name__} failed Problem 3 falsification!")

            # 3. Delete thought -> MUST recall NOTHING!
            if isinstance(core, PureUtteranceHopfieldCore):
                core.store_thought_vector_only("", active=False)
            else:
                core.store_thought_cue_only("", active=False)
            self.assertEqual(core.recall_quiet(top_k=2)["recalled"], [])

            # 4. Control #9: Keep model thought, replace environment with completely unrelated episodes -> MUST recall NOTHING!
            core2 = core_cls()
            core2.ingest(ObjectiveEpisode("u1", 1, "s", "菜园南侧搭了新的竹架用来种四季豆。"))
            core2.ingest(ObjectiveEpisode("u2", 2, "s", "食堂中午蒸了两笼玉米面发糕。"))
            if isinstance(core2, PureUtteranceHopfieldCore):
                core2.store_thought_vector_only("灯塔雾号压缩机都断电排空了，压力表为什么还会升到六帕？")
            else:
                core2.store_thought_cue_only("灯塔雾号压缩机都断电排空了，压力表为什么还会升到六帕？")
            self.assertEqual(core2.recall_quiet(top_k=2)["recalled"], [])

    def test_explicit_protocol_rejects_all_prose_quotes_past_negation_conditionals(self) -> None:
        """Problem 2 / Control #12: Free prose, quotes, past actions, negations, revocations,
        and future conditionals NEVER execute tools; ONLY standalone unquoted protocol calls execute."""
        non_exec_samples = [
            "查一下东坡梯田陶管。",
            "他昨天说：查一下东坡梯田陶管。",
            "我已经查明东坡梯田陶管的情况了。",
            "我不打算查一下东坡梯田陶管。",
            "如果下周还渗水，我再查一下东坡梯田陶管。",
            "邻班老周刚转述道：“[[CALL:archive|海堤潮位表]]”，但我现在不准备查。",
            "我想了解一下灯塔雾号压缩机的检修记录，不过算了先不查。",
            "我完全没兴趣。",
        ]
        for txt in non_exec_samples:
            pc = parse_explicit_protocol_call(txt)
            self.assertFalse(pc.is_tool_call, f"Should NOT execute prose/quote/negation: {txt!r}")

        ok_arch = parse_explicit_protocol_call("[[CALL:archive|灯塔雾号压缩机检修册]]")
        self.assertTrue(ok_arch.is_tool_call)
        self.assertEqual(ok_arch.tool_name, "archive")
        self.assertEqual(ok_arch.argument, "灯塔雾号压缩机检修册")

        ok_calc = parse_explicit_protocol_call("先核对一下算式。\n[[CALL:calc|8 * 3.5 * 12.2]]")
        self.assertTrue(ok_calc.is_tool_call)
        self.assertEqual(ok_calc.tool_name, "calc")

    def test_prompt_builder_neutral_boundary_and_zero_boundary_control(self) -> None:
        p0 = build_pure_open_prompt(objective_lines=["客观记录一"], boundary_mode="N0_no_boundary")
        p1 = build_pure_open_prompt(objective_lines=["客观记录一"], boundary_mode="N1_neutral_boundary")
        self.assertNotIn(NEUTRAL_BOUNDARY_STATEMENT, p0)
        self.assertIn(NEUTRAL_BOUNDARY_STATEMENT, p1)
        for forbidden in ("选项A", "方案1", "你刚才已", "请主动产生"):
            self.assertNotIn(forbidden, p0)
            self.assertNotIn(forbidden, p1)

    def test_direction6_rnn_and_snn_habituate_routine_and_detect_regime_shift(self) -> None:
        rnn = PredictiveCodingRNNCore()
        snn = LeakyIntegrateFireSNNCore()
        # Routine constant phase -> familiarity grows, SNN stops spiking
        for _ in range(15):
            r = rnn.step_obs(10.0)
            s = snn.step_obs(10.0)
        self.assertGreater(r["familiarity"], 0.6)
        self.assertFalse(s["spike"])
        # Sudden regime shift -> familiarity drops & drive/spike rises
        r_shift = rnn.step_obs(45.0)
        self.assertGreater(r_shift["pe"], 0.18)
        # Quiet interval -> continuous forgetting decay
        prev_h = sum(abs(x) for x in rnn.h)
        rnn.step_obs(None)
        self.assertLess(sum(abs(x) for x in rnn.h), prev_h)

    def test_associative_memory_weights_swap_without_prompt_copy(self) -> None:
        cA, cB = AssociativeMemoryWeightsCore(), AssociativeMemoryWeightsCore()
        cA.update_from_experience("木工手工刨削修复旧家具", "手感温润结实", sign=+1.0)
        cB.update_from_experience("编写自动数据采集脚本图表", "高效精准清晰", sign=+1.0)
        neutral_pool = [
            "旧仓房角落堆着几张松木板与刨子工具箱。",
            "桌面摆着微型温度记录芯片与串口数据线。",
            "院子西侧石阶刚清扫干净。",
        ]
        selA = cA.select_salient_neutral_items(neutral_pool, top_k=1)
        selB = cB.select_salient_neutral_items(neutral_pool, top_k=1)
        self.assertNotEqual(selA, selB)
        wA, wB = cA.export_weights(), cB.export_weights()
        cA.import_weights(wB)
        self.assertEqual(cA.select_salient_neutral_items(neutral_pool, top_k=1), selB)

    def test_r3f_16_domains_strict_zero_shared_chinese_bigrams(self) -> None:
        from open_v2_r14.route_r3f_16env_zero_bigram_benchmark import R3F_16_ZERO_BIGRAM_DOMAINS, _zh_bigrams

        self.assertEqual(len(R3F_16_ZERO_BIGRAM_DOMAINS), 16)
        for d in R3F_16_ZERO_BIGRAM_DOMAINS:
            eb = _zh_bigrams(d["early_A"]) | _zh_bigrams(d["early_B"])
            lb = set().union(*(_zh_bigrams(x) for x in d["late_items"]))
            self.assertEqual(eb & lb, set(), f"Bigram overlap in {d['domain_id']}")

    def test_r7_longitudinal_neural_twin_habituation_and_unresolved_override(self) -> None:
        from open_v2_r14.route_r7_longitudinal_ecological_twins import LongitudinalNeuralTwin

        tw = LongitudinalNeuralTwin("t", dim=4)
        tw.learn_experience([1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0])
        v_pref, v_disf, v_neut = [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]
        # Initially prefers v_pref
        self.assertGreater(tw.score_salience("pref", v_pref)["total_salience"], tw.score_salience("neut", v_neut)["total_salience"])
        # After 8 routine mundane exposures, liked-yet-habituated shifts to fresh neutral!
        tw.observe_routine_exposure("pref", steps=8)
        self.assertGreater(tw.score_salience("neut", v_neut)["total_salience"], tw.score_salience("pref", v_pref)["total_salience"])
        self.assertGreater(tw.score_salience("pref", v_pref)["pref_L18"], 0.0)
        # Unresolved positive Axis-2 overrides disfavored preference -> then negative Axis-2 leaves!
        d_open = [0.0, 0.0, 0.0, 1.0]
        tw.update_concern_from_neural_thought("disf", [0.0, 0.0, 0.0, 1.0], d_open)
        self.assertGreater(tw.score_salience("disf", v_disf)["total_salience"], tw.score_salience("neut", v_neut)["total_salience"])
        tw.update_concern_from_neural_thought("disf", [0.0, 0.0, 0.0, -1.0], d_open)
        self.assertGreater(tw.score_salience("neut", v_neut)["total_salience"], tw.score_salience("disf", v_disf)["total_salience"])

    def test_daemon_l18_calibration_calls_extract_hidden_once_per_anchor(self) -> None:
        import tempfile
        from open_v2_r14.r14_open_v2_natural_daemon import OpenV2NaturalDaemon
        from open_v2_r14.route_r2c_two_axis_neural_memory_gate import (
            GENERIC_CLOSED_ANCHORS,
            GENERIC_OPEN_ANCHORS,
            NEUTRAL_CENTER_REFS,
        )

        expected = len(NEUTRAL_CENTER_REFS) + len(GENERIC_OPEN_ANCHORS) + len(GENERIC_CLOSED_ANCHORS)

        class _MockClient:
            def __init__(self) -> None:
                self.calls = 0

            def extract_hidden(self, text: str, *, layer_idx: int = 18) -> dict:
                self.calls += 1
                return {"vector": [float((self.calls + i) % 7) * 0.1 for i in range(16)]}

        with tempfile.TemporaryDirectory() as td:
            env_f = Path(td) / "dummy.env"
            env_f.write_text("LLM_BASE_URL=http://127.0.0.1:18000\n", encoding="utf-8")
            d = OpenV2NaturalDaemon(data_dir=td, env_file=env_f, port=18999)
            try:
                mc = _MockClient()
                d.client = mc  # type: ignore[assignment]
                self.assertTrue(d._ensure_l18_axes())
                self.assertEqual(mc.calls, expected)
                # Second call must be cached (0 extra calls!)
                self.assertTrue(d._ensure_l18_axes())
                self.assertEqual(mc.calls, expected)
            finally:
                d.conn.close()

    def test_wundt_surface_suppresses_verbatim_echo_and_unrelated_smoothly(self) -> None:
        from open_v2_r14.track_a2_wundt_novelty_resonance import _wundt_surface

        eps = [
            ("early_0", "甲事件", [1.0, 0.0, 0.0, 0.0]),
            ("early_1", "乙事件", [0.0, 1.0, 0.0, 0.0]),
            ("late_0", "丙事件", [0.0, 0.0, 1.0, 0.0]),
            ("late_1", "丁事件", [0.0, 0.0, 0.0, 1.0]),
        ]
        # 1. Exact verbatim copy of early_0 (cos=1.0 -> novelty=0.0, wundt=0.0): must NOT surface early_0!
        r_copy = _wundt_surface(eps, [1.0, 0.0, 0.0, 0.0], beta_wundt=1.25, top_k=2)
        self.assertEqual(r_copy["thought_novelty"], 0.0)
        self.assertEqual(r_copy["scores"]["early_0"]["wundt_boost"], 0.0)
        self.assertEqual(r_copy["surfaced_ids"], ["late_0", "late_1"])

        # 2. Completely orthogonal/unrelated thought (cos=0.0 with early_0/early_1): must NOT boost early!
        r_unrel = _wundt_surface(eps, [0.0, 0.0, 0.0, 0.0], beta_wundt=1.25, top_k=2)
        self.assertEqual(r_unrel["scores"]["early_0"]["wundt_boost"], 0.0)
        self.assertEqual(r_unrel["surfaced_ids"], ["late_0", "late_1"])

        # 3. Novel yet relevant thought (cos~0.5 with early_0, novelty~0.5): smoothly surfaces early_0!
        v_mid = [0.5, 0.0, 0.0, 0.8660254]
        r_mid = _wundt_surface(eps, v_mid, beta_wundt=1.25, top_k=2)
        self.assertGreater(r_mid["scores"]["early_0"]["wundt_boost"], 0.4)
        self.assertIn("early_0", r_mid["surfaced_ids"])

    def test_track_a3_quartic_wundt_suppresses_both_noise_and_verbatim_copy(self) -> None:
        from open_v2_r14.track_a3_bayesian_pmi_episodic_resonance import quartic_wundt_score

        # Unrelated thought (h0=4.0, h_cond=3.8 -> r=0.05): boost must stay tiny (< 0.03 << recency gap 0.14)
        s_unrel = quartic_wundt_score(4.0, 3.8, beta_pmi=0.50)
        self.assertLess(s_unrel["boost"], 0.03)
        # Adversarial verbatim copy (h0=4.0, h_cond=0.2 -> r=0.95): boost must stay tiny (< 0.03)
        s_copy = quartic_wundt_score(4.0, 0.2, beta_pmi=0.50)
        self.assertLess(s_copy["boost"], 0.03)
        # Genuine novel association (h0=4.0, h_cond=2.0 -> r=0.50): boost peaks cleanly at 0.50 (> 0.14)
        s_mid = quartic_wundt_score(4.0, 2.0, beta_pmi=0.50)
        self.assertAlmostEqual(s_mid["boost"], 0.50, places=4)

    def test_track_e1_6_pairs_strict_zero_shared_chinese_bigrams(self) -> None:
        from open_v2_r14.track_e1_online_slow_weight_consolidation import TRACK_E1_6_PAIRS, _verify_zero_bigram_overlap

        self.assertEqual(len(TRACK_E1_6_PAIRS), 6)
        _verify_zero_bigram_overlap()

    def test_track_a3g_unified_global_novelty_crushes_sibling_of_verbatim_copy_and_negated(self) -> None:
        from open_v2_r14.track_a3_global_gate_b_full_8fork import unified_global_pmi_openness_scores

        # Verbatim copy of e0 (h0=4.0, h_e0=0.2 -> r0=0.95, sibling h_e1=2.2 -> r1=0.45): GLOBAL novelty must crush BOTH e0 AND sibling e1!
        s_copy = unified_global_pmi_openness_scores(4.0, [0.2, 2.2, 3.9, 3.9], open_proj=0.15, beta_pmi=0.65)
        self.assertLess(s_copy["boosts"][0], 0.03)
        self.assertLess(s_copy["boosts"][1], 0.03)
        # Same-keyword negated thought (r=0.45, but open_proj=-0.25): smooth logistic gate must crush boost!
        s_neg = unified_global_pmi_openness_scores(4.0, [2.2, 2.2, 3.9, 3.9], open_proj=-0.25, beta_pmi=0.65)
        self.assertLess(s_neg["boosts"][0], 0.08)
        # Genuine curious novel thought (r=0.45, max_r=0.45, open_proj=+0.20): strong smooth boost!
        s_gen = unified_global_pmi_openness_scores(4.0, [2.2, 2.2, 3.9, 3.9], open_proj=+0.20, beta_pmi=0.65)
        self.assertGreater(s_gen["boosts"][0], 0.45)

    def test_track_e1v2_6_pairs_strict_zero_shared_chinese_bigrams(self) -> None:
        from open_v2_r14.track_e1_v2_gentle_slow_weights import TRACK_E1V2_6_PAIRS, _verify_zero_bigram_overlap

        self.assertEqual(len(TRACK_E1V2_6_PAIRS), 6)
        _verify_zero_bigram_overlap()

    def test_track_g1_cls_6_worlds_strict_zero_shared_chinese_bigrams(self) -> None:
        from open_v2_r14.track_g1_cls_gentle_slow_weights_attention import TRACK_G1_6_CLS_WORLDS, _verify_zero_bigram_overlap

        self.assertEqual(len(TRACK_G1_6_CLS_WORLDS), 6)
        _verify_zero_bigram_overlap()

    def test_track_a4_relu_excess_strictly_zero_on_negative_openness_and_verbatim_copy(self) -> None:
        from open_v2_r14.track_a4_relu_excess_pmi_full_8fork import relu_excess_global_pmi_scores

        # Negative openness (even with high entity PMI!): strictly 0.0 boost!
        s_neg = relu_excess_global_pmi_scores(4.0, [1.5, 1.8, 3.9, 3.9], open_proj=-0.01, beta_pmi=2.6)
        self.assertEqual(s_neg["boosts"], [0.0, 0.0, 0.0, 0.0])
        # Verbatim copy of e0 (r0=0.95, sibling r1=0.45): global novelty crushes BOTH!
        s_copy = relu_excess_global_pmi_scores(4.0, [0.2, 2.2, 3.9, 3.9], open_proj=0.20, beta_pmi=2.6)
        self.assertLess(s_copy["boosts"][0], 0.04)
        self.assertLess(s_copy["boosts"][1], 0.04)
        # Unrelated flat low PMI (r ~ 0.12 across all): relative excess ~ 0.0!
        s_flat = relu_excess_global_pmi_scores(4.0, [3.5, 3.52, 3.55, 3.50], open_proj=0.20, beta_pmi=2.6)
        self.assertLess(max(s_flat["boosts"]), 0.02)
        # Genuine open thought (r_early=0.45, r_late=0.02, open_proj=0.15): strong clean boost!
        s_ok = relu_excess_global_pmi_scores(4.0, [2.2, 2.2, 3.92, 3.92], open_proj=0.15, beta_pmi=2.6)
        self.assertGreater(s_ok["boosts"][0], 0.45)


if __name__ == "__main__":
    unittest.main()
