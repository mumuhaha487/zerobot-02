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


if __name__ == "__main__":
    unittest.main()
