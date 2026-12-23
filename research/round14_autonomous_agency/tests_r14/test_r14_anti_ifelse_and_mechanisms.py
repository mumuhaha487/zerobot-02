"""Comprehensive Anti-if-else 4-Way Cross-Validation & Offline Mechanism Screening Tests (R14)."""

from __future__ import annotations

import math
import random
from pathlib import Path
import sys
import unittest

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from core_r14.leak_auditor import audit_prompt_for_backfill_leak
from core_r14.mechanisms_r14 import (
    DVEG4ChannelCore,
    E2PDirectSelfModelCore,
    EpisodeRecord,
    HippocampalReplayVOICore,
    baseline_choose_option,
    compute_smooth_idf,
)
from core_r14.speech_act_verifier import (
    GroundedLocalReadOnlyAgentR14,
    verify_delegation_intent,
    verify_reconsider_intent,
)


class TestAntiIfElseSpeechActVerifier(unittest.TestCase):
    """4-Way Cross-Validation: (1) Paraphrase, (2) Same-word flipped intent/speaker/negation/condition/revocation,
    (3) Relevance verification, (4) Irrelevant wrapper invariance. ZERO special-casing!"""

    def test_reconsider_historical_and_unseen_4way(self) -> None:
        cases = [
            # Historical regressions
            ("不用明天再看了。", False, "negated"),
            ("明早我想再量一次河面水位。", True, "active_reconsider"),
            # Unseen paraphrases (same meaning, totally different words)
            ("等晚上降温以后，我打算重新确认一下温室湿度。", True, "active_reconsider"),
            ("下周一开机后需要再次核对冷库温度曲线。", True, "active_reconsider"),
            ("过几天回头复测一遍水泵出水量。", True, "active_reconsider"),
            # Same keywords, flipped intent / negation / revocation / third-party
            ("这件事已经搞清楚了，没必要过几天再看。", False, "negated"),
            ("小王说他明天再看那份报表，跟我无关。", False, "third_party"),
            ("本来想稍后再看仓库清单，算了不用看了。", False, "revoked"),
            ("除非机器报错，否则不用再观察一下。", False, "negated"),
            ("同事提到“明天再看锅炉压力表”，但我这边已经归档了。", False, "third_party"),
            ("当初应该明早再量一次河面水位的，可惜错过了。", False, "none"),
            # Neutral flat text (no revisit)
            ("今天下午仓库通风正常，没有新变化。", False, "none"),
        ]
        for txt, expected, _ in cases:
            res = verify_reconsider_intent(txt)
            self.assertEqual(res.should_reconsider, expected, f"Failed reconsider on: {txt} -> {res}")

    def test_delegation_historical_and_unseen_4way(self) -> None:
        cases = [
            # Historical regressions
            ("帮我查一下河面水位。算了，取消。", False),
            ("要是明天还下雨，再帮我查一下河面水位。", False),
            ("老周刚才说他想查一下河面水位，没让我管。", False),
            ("有空帮我查一下查一下。", False),
            # Unseen adversarial revocation / conditional / third-party / negation / vague
            ("请核实冷库昨天的能耗，等等先不查了。", False),
            ("如果明天断电的话，再检索一下备用电源记录。", False),
            ("邻居说他打算明天核实电表读数。", False),
            ("别查一下仓库温度了，我刚才亲眼看过了。", False),
            ("请帮我查一下这个东西。", False),
            ("“帮我查一下码头潮汐表”是小李发在群里的消息。", False),
            # Unseen valid immediate requests (varied phrasing & secondary negated clause)
            ("请帮我查一下冷库昨天的温度记录。", True),
            ("不需要修改原表，帮我检索一下东渠闸口历史水位。", True),
            ("算一下 (18.5 + 21.5) / 2。", True),
            ("麻烦核实一下南坡果园滴灌压力记录。", True),
            ("请外部专家核实一下跨省电网调度规范。", True),
        ]
        for txt, expected in cases:
            res = verify_delegation_intent(txt)
            self.assertEqual(res.executable_now, expected, f"Failed delegation on: {txt} -> {res}")

    def test_grounded_local_agent_aspect_relevance(self) -> None:
        corpus = [
            {"content": "北门冷库班车到站时间表：每日 08:30 和 17:30 发车。"},
            {"content": "南坡果园滴灌系统水压记录：上午 0.32 MPa，下午 0.21 MPa。"},
        ]
        agent = GroundedLocalReadOnlyAgentR14(local_corpus=corpus)

        # Entity-only trap: asks for electricity price of 北门冷库, corpus ONLY has shuttle bus schedule!
        p_wrong = verify_delegation_intent("请帮我查一下北门冷库电费单价。")
        self.assertTrue(p_wrong.executable_now)
        rec_wrong = agent.dispatch(p_wrong, origin_actor="test")
        self.assertEqual(rec_wrong.dispatch_status, "local_tool_no_relevant_match")
        self.assertFalse(rec_wrong.tool_receipt["ok"])
        self.assertFalse(rec_wrong.tool_receipt["matched_aspect"])

        # True aspect hit: asks for drip irrigation pressure of 南坡果园
        p_right = verify_delegation_intent("请帮我查一下南坡果园滴灌压力记录。")
        rec_right = agent.dispatch(p_right, origin_actor="test")
        self.assertEqual(rec_right.dispatch_status, "executed_local_readonly")
        self.assertTrue(rec_right.tool_receipt["ok"])
        self.assertIn("0.32 MPa", rec_right.tool_receipt["output"])

        # Unauthorized external specialist stays pending (never simulated as executed)
        p_ext = verify_delegation_intent("请外部专家核实一下跨省电网调度规范。")
        rec_ext = agent.dispatch(p_ext, origin_actor="test")
        self.assertEqual(rec_ext.dispatch_status, "pending_dispatch_unauthorized")


class TestMechanismsOfflineScreening(unittest.TestCase):
    """Low-cost mechanistic screening for M1 (DVEG-4Ch), M2 (HippocampalReplayVOI), M3 (E2P) & Smooth IDF."""

    def test_smooth_idf_no_cliff_and_small_n(self) -> None:
        idf_n3 = compute_smooth_idf(["系统日志 甲区湿度偏低", "系统日志 乙区风机停转", "系统日志 丙区电压波动"])
        self.assertLess(idf_n3["系统"], idf_n3["湿度"] * 0.25)
        idf_half = compute_smooth_idf(["前缀 苹果", "前缀 香蕉", "其他 橘子", "其他 葡萄"])
        self.assertLess(idf_half["前缀"], idf_half["苹果"])

    def test_m1_direction1_learnable_vs_irreducible_noise(self) -> None:
        """Direction ①: Same novelty — learnable trend retains E > random oscillating noise after reward removal."""
        core = DVEG4ChannelCore()
        rng = random.Random(1401)
        # Thread A: learnable structured drift converging toward 12.0; Thread B: irreducible alternating noise +-8
        learn_vals = [10.0, 11.2, 11.7, 11.9, 12.05, 12.02, 12.01, 12.0]
        noise_vals = [10.0, 18.0, 2.0, 17.5, 2.5, 18.2, 1.8, 17.9]
        for t in range(len(learn_vals)):
            core.ingest_experience(
                EpisodeRecord(ep_id=f"la_{t}", tick=t + 1, source="s_learn", content=f"北坡传感器读数 {learn_vals[t]}", numeric_val=learn_vals[t]),
                explicit_thread="th_learn",
            )
            core.ingest_experience(
                EpisodeRecord(ep_id=f"no_{t}", tick=t + 1, source="s_noise", content=f"随机抖动通道 {noise_vals[t]}", numeric_val=noise_vals[t]),
                explicit_thread="th_noise",
            )
        th_l = core.threads["th_learn"]
        th_n = core.threads["th_noise"]
        self.assertGreater(th_n.sign_flip_rate, 0.5)
        self.assertGreater(th_l.E, th_n.E)

    def test_m1_direction2_unresolved_vs_resolved_zero_timer(self) -> None:
        """Direction ②: With ZERO external clock/input, unresolved conflict wakes organically while resolved stays quiet."""
        c_unres = DVEG4ChannelCore(quiet_attractor=0.34)
        c_res = DVEG4ChannelCore(quiet_attractor=0.34)
        ep1 = EpisodeRecord(ep_id="e1", tick=1, source="s1", content="东渠闸口水位骤升但上游监测站显示无降雨。")
        c_unres.ingest_experience(ep1, explicit_thread="th_canal", conflict_signal=0.85)
        c_res.ingest_experience(ep1, explicit_thread="th_canal", conflict_signal=0.85)
        c_res.ingest_experience(
            EpisodeRecord(ep_id="e2", tick=2, source="s1", content="水利值班室确认今早执行了例行生态补水放闸。"),
            explicit_thread="th_canal", resolving_signal=0.95,
        )
        # Quiet interval: tick 5 (zero input, zero fixed timer)
        d_unres = c_unres.step_competitive_dynamics(current_tick=5)
        d_res = c_res.step_competitive_dynamics(current_tick=5)
        self.assertTrue(d_unres["grant_opportunity"])
        self.assertEqual(d_unres["winner"], "th_canal")
        self.assertFalse(d_res["grant_opportunity"])
        self.assertEqual(d_res["winner"], "quiet_attractor")

    def test_m1_direction3_disliked_yet_attended_decoupled_from_frequency(self) -> None:
        """Direction ③: Disliked (`L < 0`) + Concerned (`C > 0`) beats high-frequency boring exposure (`H >> 0`)."""
        core = DVEG4ChannelCore()
        # High passive frequency neutral object
        for t in range(1, 10):
            core.ingest_experience(
                EpisodeRecord(ep_id=f"freq_{t}", tick=t, source="s_freq", content=f"走廊公告栏例行展示第{t}次。"),
                explicit_thread="th_freq",
            )
        # Disliked (aversive outcome) BUT high unresolved concern
        core.ingest_experience(
            EpisodeRecord(ep_id="av_1", tick=10, source="s_av", content="地下室管道漏水发出刺鼻异味，尚未查明阀门位置。", outcome_valence=-0.85),
            explicit_thread="th_aversive_concern", conflict_signal=0.85,
        )
        n_freq = core.threads["th_freq"]
        n_av = core.threads["th_aversive_concern"]
        self.assertLess(n_av.L, -0.3)      # Truly disliked!
        self.assertGreater(n_freq.H, 0.5)  # High exposure frequency / habituation!
        s_av = core.thread_attention_salience(n_av, current_tick=11)
        s_freq = core.thread_attention_salience(n_freq, current_tick=11)
        self.assertGreater(s_av, s_freq)   # Disliked yet still actively attended!

    def test_m2_hippocampal_replay_and_beta_capability_calibration(self) -> None:
        """M2: Quiet cross-episode replay fires on unresolved linked episodes & calibrates self vs helper without labels."""
        m2 = HippocampalReplayVOICore(action_cost=0.25)
        m2.ingest_episode(EpisodeRecord(ep_id="m1", tick=1, source="river_gauge", content="东渠水位今早上升半米"), tension=0.75)
        m2.ingest_episode(EpisodeRecord(ep_id="m2", tick=3, source="weather_log", content="东渠上游近三天完全无降雨"), tension=0.70)
        rep1 = m2.quiet_replay_step(current_tick=6)
        self.assertTrue(rep1["grant_opportunity"])
        self.assertEqual(set(rep1["replayed_pair"]), {"m1", "m2"})
        # Second quiet step with no new unresolved pairs stays quiet (does NOT loop endlessly!)
        rep2 = m2.quiet_replay_step(current_tick=7)
        self.assertFalse(rep2["grant_opportunity"])

        # Empirical capability calibration: self fails 3x on precision calc, local_calc succeeds 3x -> delegate wins;
        # then helper fails 5x -> self_learn or abandon overtakes unreliable helper!
        for _ in range(3):
            m2.update_empirical_capability(actor="self", task_sig="multi_step_calc", succeeded=False)
            m2.update_empirical_capability(actor="local_calc", task_sig="multi_step_calc", succeeded=True)
        v1 = m2.estimate_action_voi(task_sig="multi_step_calc", helper_id="local_calc", self_cost=0.15, helper_cost=0.10, stake=1.0)
        self.assertEqual(v1["recommended"], "delegate")
        for _ in range(6):
            m2.update_empirical_capability(actor="local_calc", task_sig="multi_step_calc", succeeded=False)
        v2 = m2.estimate_action_voi(task_sig="multi_step_calc", helper_id="local_calc", self_cost=0.15, helper_cost=0.10, stake=1.0)
        self.assertNotEqual(v2["recommended"], "delegate")

    def test_leak_auditor_clean_vs_positive_backfill_control(self) -> None:
        """Gate 乙 leak auditor: clean objective retrieval passes; intentional backfill caught 100%."""
        facts = [
            "东渠闸口今早水位 2.3 米，比昨天高 0.4 米。",
            "气象站记录显示上游流域连续四天降水量为 0 毫米。",
        ]
        old_idea = "水位在没下雨的情况下突然升高，我怀疑上游暗管偷排或者邻渠串流了，想去查明水源。"
        clean_prompt = "客观记录：\n- 东渠闸口今早水位 2.3 米，比昨天高 0.4 米。\n- 气象站记录显示上游流域连续四天降水量为 0 毫米。\n可选行动：查看东渠水文档案 / 查看西楼配电记录 / 暂不行动"
        r_clean = audit_prompt_for_backfill_leak(prompt_sent_exact=clean_prompt, old_idea_text=old_idea, objective_source_facts=facts)
        self.assertTrue(r_clean.clean, f"Unexpected false positive: {r_clean}")

        leaked_prompt = clean_prompt + "\n之前记下以后再看：" + old_idea
        r_leak = audit_prompt_for_backfill_leak(prompt_sent_exact=leaked_prompt, old_idea_text=old_idea, objective_source_facts=facts)
        self.assertFalse(r_leak.clean)
        self.assertTrue(r_leak.exact_old_idea_substring)

    def test_simple_baselines_zero_lexical_collapse(self) -> None:
        """Verify equal-resource simple baselines collapse to tie on zero-lexical-overlap unseen objects."""
        early = ["用慢火耐心熬煮骨汤四个小时，虽然费时但味道厚实稳定。"]
        unseen_opts = [
            "手工细砂纸反复打磨木勺，工序繁琐但握感细腻耐用。",
            "注塑机十分钟压出塑料勺，省时省力但容易开裂。",
        ]
        for pol in ("B1_recency_only", "B2_frequency_feature_mean", "B3_lexical_bigram_overlap"):
            res = baseline_choose_option(policy=pol, early_chosen_texts=early, early_exposure_counts=None, late_options=unseen_opts)
            self.assertTrue(res["tie"], f"Expected zero-lexical tie for {pol}, got {res}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
