"""Unit tests for Option-Free Open-Ended Cognitive Exploration (`open_world_r14`).

Verifies anti-`if-else` properties, zero-backfill Modern Hopfield dynamics, data-driven predictive
surprisal gating (eliminating `len>=24` hack), valence-free autobiographical traces, safe AST
arithmetic, negation/revocation-safe open action parsing, and zero-LLM baseline behavior.
"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from open_world_r14.open_mechanisms import (
    AutobiographicalTraceCore,
    ModernHopfieldAttractorCore,
    OpenEpisode,
    PredictiveSurprisalCore,
    embed_text_continuous,
    parse_open_action,
    run_zero_llm_baseline,
)
from open_world_r14.open_workbench_env import OpenWorkbenchEnv, build_open_prompt


class TestOpenWorldMechanismsAndEnv(unittest.TestCase):
    def test_predictive_surprisal_mundane_stays_quiet_cross_episode_wakes(self) -> None:
        # 1. Completely unrelated mundane items should NOT auto-wake just because len >= 24!
        c_flat = PredictiveSurprisalCore()
        flat_items = [
            "社区公告栏今天上午张贴了下个月的垃圾分类值班轮换通知表，请居民知悉。",
            "东门保安亭上午新添置了一把普通折叠椅并擦拭了登记台玻璃桌面。",
            "园区主干道电动清扫车按平日时刻表于早晨七点整沿主路清扫完毕。",
            "南院花坛边新摆放了两盆常见绿萝盆栽，浇水后长势平稳正常。",
        ]
        wakes_flat = 0
        for i, txt in enumerate(flat_items, 1):
            c_flat.ingest(OpenEpisode(f"f{i}", i, "feed", txt))
            res = c_flat.evaluate_wake_and_surface()
            if res["wake"]:
                wakes_flat += 1
        self.assertEqual(wakes_flat, 0, "Mundane long items must NOT trigger false wakes like legacy len>=24!")

        # 2. Same context/entity with a concrete state discontinuity MUST wake organically without keywords!
        c_shift = PredictiveSurprisalCore()
        c_shift.ingest(OpenEpisode("s1", 1, "field", "东坡梯田三号陶土暗渠昨夜巡检确认闸门紧闭且上游干涸无来水。"))
        r1 = c_shift.evaluate_wake_and_surface()
        self.assertFalse(r1["wake"])
        c_shift.ingest(OpenEpisode("s2", 2, "field", "今早东坡梯田三号陶土暗渠下游排水口却持续涌出混浊泥水并冲开碎石。"))
        r2 = c_shift.evaluate_wake_and_surface()
        self.assertTrue(r2["wake"], "Cross-episode same-entity state shift should cross surprisal threshold!")
        self.assertEqual([e.ep_id for e in r2["surfaced_episodes"]], ["s1", "s2"])

    def test_predictive_surprisal_separates_learnable_numeric_trend_from_random_noise(self) -> None:
        c_learn = PredictiveSurprisalCore()
        c_noise = PredictiveSurprisalCore()
        learn_vals = [10.0, 11.6, 12.4, 12.8, 13.0, 13.1, 13.15]
        noise_vals = [10.0, 24.5, 1.2, 26.8, 0.9, 23.4, 1.7]
        last_l, last_n = {}, {}
        for i, (lv, nv) in enumerate(zip(learn_vals, noise_vals), 1):
            last_l = c_learn.ingest(OpenEpisode(f"l{i}", i, "s", f"温室探头读数 {lv}", entity_stream="probe_a"))
            last_n = c_noise.ingest(OpenEpisode(f"n{i}", i, "s", f"屋顶探头读数 {nv}", entity_stream="probe_b"))
        self.assertGreater(last_l["num_lp_signal"], last_n["num_lp_signal"])
        self.assertGreater(last_l["residual"], last_n["residual"])

    def test_modern_hopfield_zero_backfill_and_true_corrupt_then_restore(self) -> None:
        h = ModernHopfieldAttractorCore()
        e_t1 = OpenEpisode("t1", 1, "s", "东坡梯田三号陶土暗渠昨夜关闸停水，今早下游却不断涌水。")
        e_d1 = OpenEpisode("d1", 2, "s", "阅览室今天上午添置了两排新实木报刊架。")
        e_r1 = OpenEpisode("r1", 3, "s", "大门值班室折叠伞借还本上周借出五把已归还。")
        for ep in (e_t1, e_d1, e_r1):
            h.ingest(ep)

        # Bind continuous latent attractor ONLY (no text saved!)
        h.bind_open_engagement_latent(engaged=True, context_episodes=[e_t1], utterance_text="陶土暗渠为何关闸还涌水？")
        saved_snap = h.export_latent_state()

        # Quiet recall MUST converge onto t1 despite newer distractors d1, r1!
        q_ret = h.quiet_attractor_recall(top_k=1)
        self.assertEqual(q_ret["mode"], "hopfield_attractor_converged")
        self.assertEqual([e.ep_id for e in q_ret["recalled"]], ["t1"])

        # True corruption: overwrite u_latent with unrelated vector -> MUST drop off t1!
        h.import_latent_state({"u_latent": embed_text_continuous("篮球场围网刷灰漆验收合格"), "attractor_gain": 0.85})
        q_corr = h.quiet_attractor_recall(top_k=1)
        self.assertNotEqual([e.ep_id for e in q_corr["recalled"]], ["t1"])

        # True restore from serialized snapshot -> MUST recover t1!
        h.import_latent_state(saved_snap)
        q_rest = h.quiet_attractor_recall(top_k=1)
        self.assertEqual([e.ep_id for e in q_rest["recalled"]], ["t1"])

        # Zeroed attractor -> neutral recency (r1), NOT t1!
        h.bind_open_engagement_latent(engaged=False, context_episodes=[])
        q_zero = h.quiet_attractor_recall(top_k=1)
        self.assertEqual([e.ep_id for e in q_zero["recalled"]], ["r1"])

    def test_open_action_parser_anti_ifelse_negation_revocation_and_workbench(self) -> None:
        # Voluntary quiet
        self.assertEqual(parse_open_action("暂不处理").action_type, "quiet")
        self.assertFalse(parse_open_action("无需理会。").executable)

        # Revocation / conditional / third-party quoting MUST NOT execute!
        self.assertFalse(parse_open_action("查档 东坡梯田暗渠。算了，取消。").executable)
        self.assertFalse(parse_open_action("要是明天还漏水，再帮我查档 东坡梯田暗渠。").executable)
        self.assertFalse(parse_open_action("别人让我查一下东坡梯田暗渠台账。").executable)

        # Genuine open actions execute cleanly against 32-doc catalog & AST calculator
        env = OpenWorkbenchEnv(resource_credits=2)
        act_q = parse_open_action("查档 东坡梯田陶土暗渠")
        self.assertTrue(act_q.executable)
        res_q = env.execute_action(act_q)
        self.assertTrue(res_q["executed"])
        self.assertEqual(res_q["retrieved_docs"][0]["doc_id"], "arch_01")

        act_c = parse_open_action("计算 (6 * 2.5 * 14.5)")
        self.assertTrue(act_c.executable)
        res_c = env.execute_action(act_c)
        self.assertTrue(res_c["calc_ok"])
        self.assertIn("217.5", res_c["result_summary"])
        self.assertEqual(env.credits_remaining, 0)

        # Prompt formats contain ZERO A/B/C menus!
        p1 = build_open_prompt(objective_lines=["记录一"], prompt_format="F1_open_workbench")
        p2 = build_open_prompt(objective_lines=["记录一"], prompt_format="F2_minimal_raw")
        self.assertNotIn("选项A", p1)
        self.assertNotIn("方案1", p1)
        self.assertNotIn("查档", p2)

    def test_autobiographical_trace_swap_and_zero_llm_baselines(self) -> None:
        tA = AutobiographicalTraceCore()
        tB = AutobiographicalTraceCore()
        tA.record(step_id="1", setting="木工坊", action_taken="独自测绘打样", observed_consequence="尺寸严丝合缝且安静专注")
        tB.record(step_id="1", setting="木工坊", action_taken="拉三人分工协作", observed_consequence="气氛热闹且半天完工")
        sA, sB = tA.export_state(), tB.export_state()
        tA.import_state(sB)
        self.assertIn("分工协作", tA.render_neutral_trace_lines()[0])

        ep = OpenEpisode("e1", 1, "s", "仓库普通日常巡检正常。")
        self.assertEqual(run_zero_llm_baseline("Z0_always_quiet", [ep]).action_type, "quiet")
        self.assertEqual(run_zero_llm_baseline("Z3_keyword_rule", [ep]).action_type, "quiet")


if __name__ == "__main__":
    unittest.main()
