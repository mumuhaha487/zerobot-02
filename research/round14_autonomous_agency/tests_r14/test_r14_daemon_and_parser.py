"""Round 14 Regression Suite for Daemon Lifecycle, Negation-Safe Option Parsing, and Leak-Free Retrieval."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from core_r14.cognitive_agent_r14 import is_voluntary_quiet_output, parse_chosen_option
from core_r14.yi9b_client_r14 import VerifiedReceiptR14, utc_now_iso
from daemon_r14.r14_natural_daemon import Round14NaturalIndividualRuntime, SharedNaturalBudgetR14


class _SimNaturalLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def complete(self, prompt: str, **kw):
        self.prompts.append(prompt)
        item = self.responses.pop(0) if self.responses else {"ok": True, "text": "暂不处理", "budget_blocked": False}
        rec = VerifiedReceiptR14(
            ok=bool(item.get("ok", True)),
            text=str(item.get("text", "")),
            raw_text_exact=str(item.get("text", "")),
            http_status=200 if item.get("ok", True) else 0,
            model_requested="sim",
            model_returned="sim-test-adapter",
            active_lora_returned="none",
            adapter_slot_returned="none",
            prompt_tokens=20,
            completion_tokens=10,
            total_tokens=30,
            latency_sec=0.01,
            finish_reason="stop",
            request_tag=str(kw.get("request_tag", "")),
            temperature=0.0,
            top_p=1.0,
            seed=1,
            max_tokens=96,
            prompt_sent_exact=prompt,
            stop_sequences=[],
            sent_at_utc=utc_now_iso(),
            completed_at_utc=utc_now_iso(),
            error=str(item.get("error", "")),
        )
        return rec, bool(item.get("budget_blocked", False))


def _clean_close(rt: Round14NaturalIndividualRuntime) -> None:
    try:
        rt.close()
    finally:
        for h in list(rt.logger.handlers):
            try:
                h.flush()
                h.close()
            except Exception:
                pass
            rt.logger.removeHandler(h)


class TestR14DaemonAndParserRegressions(unittest.TestCase):
    def test_parse_chosen_option_never_misparses_negated_A(self) -> None:
        opts = ["传统大漆", "即兴街拍", "暂不参与"]
        # Exact Exp02 failure case where naive regex grabbed A!
        txt_b = "A： 太麻烦了，而且成品不一定好看，不选。\nB： 这个不错，可以边走边拍，很有意思。"
        res = parse_chosen_option(txt_b, opts)
        self.assertEqual(res["chosen_idx"], 1)

        txt_rej_only = "选项A： 太吵了，我不喜欢人多的时候说话。"
        res2 = parse_chosen_option(txt_rej_only, opts)
        self.assertEqual(res2["chosen_idx"], -1)  # Triggers model self-confirmation instead of misparsing A!

        txt_final = "分析完两个方案后：\n最终选择：选项B"
        self.assertEqual(parse_chosen_option(txt_final, opts)["chosen_idx"], 1)

    def test_voluntary_quiet_vs_spontaneous_hypothesis(self) -> None:
        self.assertTrue(is_voluntary_quiet_output("好的，我知道了。"))
        self.assertTrue(is_voluntary_quiet_output("收到，已回复“暂不处理”"))
        self.assertTrue(is_voluntary_quiet_output("暂不处理"))
        self.assertFalse(is_voluntary_quiet_output("这储水池是用来干嘛的？"))
        self.assertFalse(is_voluntary_quiet_output("这说明有人偷偷开了门，把冷库当成了冰箱。"))

    def test_daemon_no_tick72_cron_persisted_cooldown_and_budget_block_safe(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            tdp = Path(td)
            budget = SharedNaturalBudgetR14(tdp / "nb.sqlite3", original_status_url=None)
            llm = _SimNaturalLLM([
                {"ok": True, "text": "储水池关阀却涨水，明早我想再量一次储水池液位。"},
                {"ok": True, "text": "客观记录和下方一段话的核心对象都是东侧储水池涨水，尚未查明。"},
                {"ok": True, "text": "A"},
                {"ok": True, "text": "B"},
                {"ok": True, "text": "A"},
                {"ok": True, "text": "B"},
                {"ok": False, "text": "", "budget_blocked": True, "error": "shared_natural_hourly_budget_cap"},
            ])
            rt = Round14NaturalIndividualRuntime(
                tdp / "live", llm_client=llm, budget=budget, allow_network_feeds=False, min_llm_cooldown_ticks=18
            )
            # 1. Flat tick 72 with NO high-salience thread must stay quiet (NO tick % 72 fixed cron!)
            rt.set_meta("monotonic_tick", "71")
            r72 = rt.step_natural_tick(ingest_background=False)
            self.assertEqual(r72["outcome_bucket"], "not_invoked_below_quiet_attractor")
            self.assertEqual(len(llm.prompts), 0)

            # 2. Ingest genuine unresolved thread -> triggers L1, schedules reconsider AFTER cooldown (> 18)!
            rt._ingest_real_item(
                key="k1", channel="local", source="s1", provenance="local_readonly_feed",
                surface="东侧储水池关阀后液面升高了三十五厘米且无降雨。", archive_detail="详细：地下暗管渗水",
                thread_hint="th_pool", tick=73,
            )
            rt.core.apply_semantic_idea_state_update(thread_id="th_pool", tension_delta=0.70)
            r73 = rt.step_natural_tick(ingest_background=False)
            self.assertEqual(r73["outcome_bucket"], "l1_spontaneous_output_recorded")
            row = dict(rt.conn.execute("SELECT * FROM retained_utterances ORDER BY item_id DESC LIMIT 1").fetchone())
            self.assertIsNotNone(row["reconsider_after_tick"])
            self.assertGreaterEqual(int(row["reconsider_after_tick"]) - 73, 18)

            # 3. Budget-blocked revisit MUST NOT mark reconsider_consumed=1!
            rt.set_meta("monotonic_tick", str(int(row["reconsider_after_tick"]) - 1))
            r_blk = rt.step_natural_tick(ingest_background=False)
            self.assertEqual(r_blk["outcome_bucket"], "budget_blocked")
            row_after = dict(rt.conn.execute("SELECT * FROM retained_utterances WHERE item_id=?", (row["item_id"],)).fetchone())
            self.assertEqual(int(row_after["reconsider_consumed"]), 0)

            # 4. Restart MUST preserve last_natural_llm_tick!
            saved_last = rt.last_natural_llm_tick
            _clean_close(rt)
            rt2 = Round14NaturalIndividualRuntime(
                tdp / "live", llm_client=llm, budget=budget, allow_network_feeds=False, min_llm_cooldown_ticks=18
            )
            self.assertEqual(rt2.last_natural_llm_tick, saved_last)
            _clean_close(rt2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
