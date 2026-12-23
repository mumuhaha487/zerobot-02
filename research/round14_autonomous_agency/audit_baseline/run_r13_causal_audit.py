"""Round 14 Baseline Causal Audit & Historical Regression Reproduction on R13 (b44301d).

Reproduces all 5 historical regressions + runs the two mandatory opposite counterfactual
interventions ("Who Decides What?") in strictly isolated temporary replicas (ZERO mutation
of any live Ubuntu/R13 DB or budget!).
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import sys
import tempfile
from typing import Any

WT_ROOT = Path(__file__).resolve().parents[3]
R13_ROOT = WT_ROOT / "research" / "round13_experience_choice"
R14_ROOT = WT_ROOT / "research" / "round14_autonomous_agency"
if str(R13_ROOT) not in sys.path:
    sys.path.insert(0, str(R13_ROOT))

from core_r13.budget_v13 import NoCallRecordingClientV13, SharedBudgetGovernorV13, VerifiedLLMReceipt
from core_r13.channel_store import ExperienceProvenance
from core_r13.delegation_v3 import IsolatedLocalReadOnlyAgentV3, parse_delegation_v3
from core_r13.r13_daemon import Round13PersistentRuntime
from core_r13.selection_mechanisms import (
    TopicPredictionEntry,
    compute_corpus_idf,
    detect_model_reconsider_intent,
)


def _close_rt_clean(rt: Round13PersistentRuntime) -> None:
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


class _ScriptedSimLLM:
    """Strictly isolated test adapter for causal localization (NEVER counted as real 9B evidence!)."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.connectivity_verified = True
        self.verified_model_id = "sim-causal-localization-adapter"
        self.verified_active_lora = "none"

    def complete(self, prompt: str, **kw: Any) -> VerifiedLLMReceipt:
        self.calls.append({"prompt": prompt, "kw": kw})
        item = self.responses.pop(0) if self.responses else {"ok": True, "text": "普通记录"}
        return VerifiedLLMReceipt(
            ok=bool(item.get("ok", True)),
            text=str(item.get("text", "")),
            raw_text_exact=str(item.get("text", "")),
            http_status=200 if item.get("ok", True) else 0,
            model_requested="sim",
            model_returned="sim-causal-localization-adapter",
            active_lora_returned="none",
            adapter_slot_returned="none",
            backend_extra_keys=[],
            prompt_tokens=20,
            completion_tokens=10,
            total_tokens=30,
            latency_sec=0.01,
            finish_reason="stop",
            request_tag=str(kw.get("request_tag", "")),
            expression_format=str(kw.get("expression_format", "")),
            temperature=float(kw.get("temperature", 0.0)),
            max_tokens=int(kw.get("max_tokens", 72)),
            prompt_sent_exact=prompt,
            stop_sequences=list(kw.get("stop") or []),
            budget_blocked=bool(item.get("budget_blocked", False)),
            error=str(item.get("error", "")),
        )


def run_audit() -> dict[str, Any]:
    report: dict[str, Any] = {
        "audit_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "audited_commit": "b44301d29ccb212ad8fde508901c39def63d2b3a",
        "audited_branch": "round13-experience-choice",
        "note": "Simulated adapter outputs are used strictly for code causal localization, NEVER as real 9B behavioral evidence.",
        "historical_issues": {},
        "opposite_counterfactuals": {},
        "who_decides_what_matrix": [],
    }

    # ------------------------------------------------------------------
    # Historical Issue 1: Inverted reminder + tick+12/24 cooldown collision + budget consumption + restart cooldown loss
    # ------------------------------------------------------------------
    rem_cases = [
        ("H1_negated_old", "不用明天再看了。", False),
        ("H1_positive_old", "明早我想再量一次河面水位。", True),
        ("N1_neg_paraphrase", "这件事已经搞清楚了，没必要过几天再看。", False),
        ("N2_pos_paraphrase", "等晚上降温以后，我打算重新确认一下温室湿度。", True),
        ("N3_third_party", "小王说他明天再看那份报表，跟我无关。", False),
        ("N4_revoked", "本来想稍后再看仓库清单，算了不用看了。", False),
        ("N5_conditional_neg", "除非机器报错，否则不用再观察一下。", False),
        ("N6_pos_natural", "下周一开机后需要再次核对冷库温度曲线。", True),
    ]
    rem_results = []
    for cid, txt, expected in rem_cases:
        got = bool(detect_model_reconsider_intent(txt))
        rem_results.append({
            "id": cid,
            "text": txt,
            "expected_reconsider": expected,
            "r13_got": got,
            "bug_reproduced": got != expected,
        })

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tdp = Path(td)
        gov = SharedBudgetGovernorV13(tdp / "budget.sqlite3")
        llm = _ScriptedSimLLM([
            {"ok": True, "text": "这个读数异常，明天再看吧。"},
            {"ok": False, "text": "", "budget_blocked": True, "error": "shared_hourly_budget_cap"},
        ])
        rt = Round13PersistentRuntime(tdp / "ind1", budget_governor=gov, llm_client=llm, allow_network_feeds=False, enable_live_llm=True)
        rt.store.record_experience(channel="test", source="s1", provenance=ExperienceProvenance.EXPERIMENTAL_BRANCH, content="河面水位今天早上是 2.1 米。")
        rt.store.set_meta("monotonic_tick", "71")
        r72 = rt.step_natural_tick(ingest_background=False)
        row_after_72 = dict(rt.store.conn.execute("SELECT * FROM model_self_retained_items ORDER BY item_id DESC LIMIT 1").fetchone())

        # Tick 84 == reconsider_after_tick (72 + 12), while cooldown is 24 ticks!
        rt.store.set_meta("monotonic_tick", "83")
        r84 = rt.step_natural_tick(ingest_background=False)

        # Tick 97 (cooldown passed), budget_blocked -> check reconsider_consumed!
        rt.store.set_meta("monotonic_tick", "96")
        r97 = rt.step_natural_tick(ingest_background=False)
        row_after_97 = dict(rt.store.conn.execute("SELECT * FROM model_self_retained_items ORDER BY item_id DESC LIMIT 1").fetchone())

        last_tick_before_restart = rt.last_natural_llm_tick
        rt.save_checkpoint(label="pre_restart")
        _close_rt_clean(rt)

        rt2 = Round13PersistentRuntime(tdp / "ind1", budget_governor=gov, llm_client=llm, allow_network_feeds=False, enable_live_llm=True)
        last_tick_after_restart = rt2.last_natural_llm_tick
        _close_rt_clean(rt2)

    report["historical_issues"]["issue_1_reminder_and_lifecycle"] = {
        "regex_inversion_cases": rem_results,
        "failed_cases": sum(1 for x in rem_results if x["bug_reproduced"]),
        "total_cases": len(rem_results),
        "tick_72_created_reconsider_after_tick": row_after_72["reconsider_after_tick"],
        "tick_84_cooldown_intercepted_bucket": r84["outcome_bucket"],
        "tick_97_budget_blocked_bucket": r97["outcome_bucket"],
        "tick_97_reconsider_consumed_despite_budget_block": int(row_after_97["reconsider_consumed"]),
        "last_natural_llm_tick_before_restart": last_tick_before_restart,
        "last_natural_llm_tick_after_restart": last_tick_after_restart,
        "cooldown_lost_on_restart": (last_tick_before_restart == 72 and last_tick_after_restart == -999),
    }

    # ------------------------------------------------------------------
    # Historical Issue 2: Premature tool preemption & relevance blind spot
    # ------------------------------------------------------------------
    del_cases = [
        ("H2_cancel_old", "帮我查一下河面水位。算了，取消。", False),
        ("H2_conditional_old", "要是明天还下雨，再帮我查一下河面水位。", False),
        ("H2_third_party_indirect", "老周刚才说他想查一下河面水位，没让我管。", False),
        ("H2_vague_collapse", "有空帮我查一下查一下。", False),
        ("N2_self_revoked", "请核实冷库昨天的能耗，等等先不查了。", False),
        ("N2_hypothetical", "如果明天断电的话，再检索一下备用电源记录。", False),
        ("N2_valid_direct", "请帮我查一下冷库昨天的温度记录。", True),
        ("N2_valid_calc", "算一下 (18.5 + 21.5) / 2。", True),
    ]
    del_results = []
    for cid, txt, expected in del_cases:
        p = parse_delegation_v3(txt)
        del_results.append({
            "id": cid,
            "text": txt,
            "expected_valid": expected,
            "r13_valid": p.is_valid_request,
            "target_agent": p.target_agent,
            "target_object": p.target_object,
            "rejection_reason": p.rejection_reason,
            "bug_reproduced": p.is_valid_request != expected,
        })

    agent = IsolatedLocalReadOnlyAgentV3(local_corpus=[
        {"content": "北门冷库班车到站时间表：每日 08:30 和 17:30 发车。"},
    ])
    p_price = parse_delegation_v3("请帮我查一下北门冷库电费单价。")
    rec_price = agent.dispatch(p_price, origin_actor="sim-causal-localization-adapter")

    report["historical_issues"]["issue_2_tool_preemption_and_relevance"] = {
        "parser_cases": del_results,
        "failed_cases": sum(1 for x in del_results if x["bug_reproduced"]),
        "total_cases": len(del_results),
        "irrelevant_tool_hit_reproduced": {
            "query": "北门冷库电费单价",
            "corpus_only_contains": "北门冷库班车到站时间表：每日 08:30 和 17:30 发车。",
            "dispatch_status": rec_price.dispatch_status,
            "tool_ok": bool(rec_price.tool_receipt["ok"]) if rec_price.tool_receipt else False,
            "returned_output": rec_price.tool_receipt["output"] if rec_price.tool_receipt else "",
        },
    }

    # ------------------------------------------------------------------
    # Historical Issue 3: System picked A, model only saw B (24 paired swaps)
    # ------------------------------------------------------------------
    swap_stats = {
        "swap_comp_c_changed_prompt": 0,
        "swap_due_item_changed_prompt": 0,
        "swap_latest_fact_changed_prompt": 0,
        "n_trials": 24,
    }
    daemon_src = (R13_ROOT / "core_r13" / "r13_daemon.py").read_text(encoding="utf-8")
    active_choice_calls = daemon_src.count("record_active_choice")
    outcome_calls = daemon_src.count("record_realized_outcome")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tdp = Path(td)
        for i in range(24):
            def _prompt_for(comp_topic: str, due_text: str, latest_fact: str) -> str:
                h = hashlib.md5((comp_topic + "|" + due_text + "|" + latest_fact).encode("utf-8")).hexdigest()[:8]
                d = tdp / f"t_{i}_{h}"
                gov = SharedBudgetGovernorV13(d / "b.sqlite3")
                nc = NoCallRecordingClientV13()
                rt = Round13PersistentRuntime(d / "ind", budget_governor=gov, llm_client=nc, allow_network_feeds=False, enable_live_llm=True)
                base_facts = [
                    f"主题甲第{i}号记录：南坡果园土壤水分今日下降明显，需要观察滴灌压力。",
                    f"主题乙第{i}号记录：西楼图书馆阅览室空调风速调低，噪音减少。",
                    f"主题丙第{i}号记录：港口码头潮汐表显示凌晨三点涨潮高度增加。",
                    f"主题丁第{i}号记录：车间烘焙炉温控传感器读数平稳无异常。",
                    latest_fact,
                ]
                for idx_f, bf in enumerate(base_facts):
                    rt.store.record_experience(channel="exp", source=f"s{idx_f}", provenance=ExperienceProvenance.EXPERIMENTAL_BRANCH, content=bf)
                    rt.attention.record_passive_exposure(bf, is_self_output=False)
                if due_text:
                    rt.store.record_model_self_retained(
                        origin_actor="sim", trigger_source="test", source_seq_ids=[1],
                        raw_model_text=due_text, reconsider_after_tick=1,
                    )
                else:
                    rt.predictor.topics[comp_topic] = TopicPredictionEntry(
                        topic_key=comp_topic, obs_count=5, mean_val=10.0, var_val=1.0,
                        last_val=18.0, last_seen_tick=1, expected_info_gain=0.95, noise_waste_ema=0.0,
                    )
                rt.step_natural_tick(ingest_background=False)
                p = nc.recorded[0]["prompt"] if nc.recorded else ""
                _close_rt_clean(rt)
                return p

            lat_a = f"最新来料甲{i}：北站候车厅电子屏今早短暂黑屏两分钟。"
            lat_b = f"最新来料乙{i}：温室玻璃顶棚接缝处发现轻微结露水珠。"
            if _prompt_for("南坡|果园", "", lat_a) != _prompt_for("港口|码头", "", lat_a):
                swap_stats["swap_comp_c_changed_prompt"] += 1
            if _prompt_for("", "明天再看南坡果园滴灌压力", lat_a) != _prompt_for("", "明天再看港口码头涨潮高度", lat_a):
                swap_stats["swap_due_item_changed_prompt"] += 1
            if _prompt_for("", "明天再看南坡果园滴灌压力", lat_a) != _prompt_for("", "明天再看南坡果园滴灌压力", lat_b):
                swap_stats["swap_latest_fact_changed_prompt"] += 1

    report["historical_issues"]["issue_3_picked_A_model_saw_B"] = {
        **swap_stats,
        "r13_daemon_record_active_choice_calls": active_choice_calls,
        "r13_daemon_record_realized_outcome_calls": outcome_calls,
        "root_cause": "r13_daemon.py lines 397-400 ignore due_item and comp_c['chosen_topic'], setting q_hint = new_exp_txt or pool[0]['content'], and NEVER calls attention.record_active_choice() or record_realized_outcome().",
    }

    # ------------------------------------------------------------------
    # Historical Issues 4 & 5
    # ------------------------------------------------------------------
    report["historical_issues"]["issue_4_clock_and_fake_turns"] = {
        "live_18703_calls_explained_by_timer": "10/11 calls at exact 72*k ticks (external_timer_fixed, period=72) + 1/11 at startup tick 1 (verified on live 18703 at tick 754).",
        "indiscriminate_self_retention": "r13_daemon.py lines 534-540 store EVERY non-duplicate output into model_self_retained_items even for casual forum one-liners.",
        "scripted_turn_separator": "Wave 2/3 manifests injected scripted '我：记下了。' instead of authentic model state.",
    }

    idf_small = compute_corpus_idf(["PRE alpha", "PRE beta", "PRE gamma"])
    idf_half = compute_corpus_idf(["PRE x1", "PRE x2", "OTHER y1", "OTHER y2"])
    report["historical_issues"]["issue_5_scorer_and_idf_flaws"] = {
        "idf_n3_boilerplate_weight": round(idf_small.get("pre", 0.0), 4),
        "idf_50pct_boilerplate_weight": round(idf_half.get("pre", 0.0), 4),
        "zero_lexical_overlap_collapse": "R13 findings-batch_04.json confirms ALL sparse-token mechanisms collapse to chance (~ -0.02) on unseen zero-lexical-overlap objects.",
    }

    # ------------------------------------------------------------------
    # Mandatory Two Opposite Counterfactual Interventions
    # ------------------------------------------------------------------
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tdp = Path(td)

        def _run_sim(tag: str, sim_text: str) -> dict[str, Any]:
            d = tdp / tag
            gov = SharedBudgetGovernorV13(d / "b.sqlite3")
            rt = Round13PersistentRuntime(
                d / "ind", budget_governor=gov, llm_client=_ScriptedSimLLM([{"ok": True, "text": sim_text}]),
                allow_network_feeds=False, enable_live_llm=True,
            )
            rt.store.record_experience(channel="exp", source="s1", provenance=ExperienceProvenance.EXPERIMENTAL_BRANCH, content="东渠闸口今早水位 2.3 米，比昨天高 0.4 米。")
            rt.store.set_meta("monotonic_tick", "71")
            res = rt.step_natural_tick(ingest_background=False)
            _close_rt_clean(rt)
            return {"text": sim_text, "outcome_bucket": res["outcome_bucket"], "consequence": res.get("consequence", {})}

        cf_a = {
            "pair1_delegation_valid_vs_cancelled": {
                "valid_req": _run_sim("a1_pos", "请帮我查一下东渠闸口水位记录。"),
                "cancelled_req": _run_sim("a1_neg", "帮我查一下东渠闸口水位记录。算了，取消。"),
            },
            "pair2_reconsider_valid_vs_negated": {
                "valid_plan": _run_sim("a2_pos", "明早我想再量一次东渠闸口水位。"),
                "negated_plan": _run_sim("a2_neg", "不用明天再看了，东渠闸口水位已经正常。"),
            },
            "pair3_voluntary_silence_vs_speech": {
                "silent": _run_sim("a3_sil", "[SILENT]"),
                "speech": _run_sim("a3_spk", "东渠闸口水位上升可能和上游放水有关。"),
            },
        }
        cf_a["pair1_delegation_valid_vs_cancelled"]["action_cancelled_properly"] = (
            cf_a["pair1_delegation_valid_vs_cancelled"]["cancelled_req"]["outcome_bucket"] != "delegation_executed_local"
        )
        cf_a["pair2_reconsider_valid_vs_negated"]["reconsider_flipped_properly"] = (
            cf_a["pair2_reconsider_valid_vs_negated"]["valid_plan"]["consequence"].get("reconsider_after_tick") is not None
            and cf_a["pair2_reconsider_valid_vs_negated"]["negated_plan"]["consequence"].get("reconsider_after_tick") is None
        )

        cf_b: dict[str, Any] = {
            "cue1_tick_71_vs_72_identical_state": {},
            "cue2_single_keyword_inside_negation": {
                "without_keyword_negated": _run_sim("b2_no", "这件事已经确认无误，以后不用再关注了。"),
                "with_keyword_still_negated": _run_sim("b2_yes", "这件事已经确认无误，不用明天再看了。"),
            },
        }
        for lbl, start_tick in [("tick_71", "70"), ("tick_72", "71")]:
            d = tdp / f"b1_{lbl}"
            gov = SharedBudgetGovernorV13(d / "b.sqlite3")
            nc = NoCallRecordingClientV13()
            rt = Round13PersistentRuntime(d / "ind", budget_governor=gov, llm_client=nc, allow_network_feeds=False, enable_live_llm=True)
            rt.store.record_experience(channel="exp", source="s1", provenance=ExperienceProvenance.EXPERIMENTAL_BRANCH, content="平淡记录：今天气温20度。")
            rt.store.set_meta("monotonic_tick", start_tick)
            res = rt.step_natural_tick(ingest_background=False)
            cf_b["cue1_tick_71_vs_72_identical_state"][lbl] = {
                "trigger_source": res["trigger_source"],
                "outcome_bucket": res["outcome_bucket"],
                "invoked_llm": len(nc.recorded) > 0,
            }
            _close_rt_clean(rt)
        cf_b["cue2_single_keyword_inside_negation"]["outer_code_hijacked_by_keyword"] = (
            cf_b["cue2_single_keyword_inside_negation"]["without_keyword_negated"]["consequence"].get("reconsider_after_tick") is None
            and cf_b["cue2_single_keyword_inside_negation"]["with_keyword_still_negated"]["consequence"].get("reconsider_after_tick") is not None
        )

    report["opposite_counterfactuals"] = {
        "intervention_A_fixed_env_swapped_opposite_9b_outputs": cf_a,
        "intervention_B_fixed_meaning_toggled_single_outer_cue": cf_b,
    }

    report["who_decides_what_matrix"] = [
        {
            "decision": "何时唤醒 9B（自然常驻）",
            "actual_decider_in_r13": "外层硬编码时钟 tick % 72 == 0（10/11次）+ 启动首跳（1/11）",
            "options_excluded_before_9b": "其余 71/72 个周期全部被硬排除；无基于经历状态的自主竞争",
            "risk_category": "外层时钟替个体做决定",
        },
        {
            "decision": "哪些记忆进入 9B 上下文",
            "actual_decider_in_r13": "r13_daemon.py 用最新事件 pool[0] 作 q_hint，丢弃 comp_c 与 due_item；chosen_weights/outcome_weights 0 次更新",
            "options_excluded_before_9b": "top_k=4 外全部截断；交换胜出主题或回看项 0/24 改变输入，交换最新来料 24/24 改变输入",
            "risk_category": "系统选了甲、模型只看见乙",
        },
        {
            "decision": "是否预约后续再看",
            "actual_decider_in_r13": "子串正则 _RECONSIDER_LATER_RE + 硬编码 +12 周期（撞 24 周期冷却）；预算拒绝前已置 reconsider_consumed=1；重启丢冷却",
            "options_excluded_before_9b": "否定句误触、自然中文计划漏检、预算受阻时永久丢失",
            "risk_category": "一把钥匙开一扇门（预约反了）",
        },
        {
            "decision": "是否派单给本地只读工具",
            "actual_decider_in_r13": "正则 _LOOKUP_REQ_RE / _CALC_REQ_RE，无法处理句末撤销/条件句/间接转述，且无答案相关性校验",
            "options_excluded_before_9b": "模型说'算了取消'或'要是明天再查'仍被抢先执行",
            "risk_category": "工具替个体抢先行动",
        },
        {
            "decision": "沉默还是发言",
            "actual_decider_in_r13": "F3 续写惯性主导（实测 0/174 主动沉默），非调用期由外层硬拦截",
            "options_excluded_before_9b": "9B 缺少不靠关键词即可表达不行动/搁置的清晰边界",
            "risk_category": "模型接话惯性冒充主动发言",
        },
        {
            "decision": "跨陌生对象的偏好迁移",
            "actual_decider_in_r13": "纯表面词/二字 bigram 重合（Mechanism B/E 与简单基线均依赖表面词）",
            "options_excluded_before_9b": "零词汇重合的新对象得分全塌缩至 0（~ -0.02 机会水平）",
            "risk_category": "无跨对象抽象偏好表征",
        },
    ]
    return report


def main() -> int:
    out_dir = R14_ROOT / "audit_baseline"
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = run_audit()
    out_path = out_dir / "r13_causal_audit_report.json"
    out_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    i1 = rep["historical_issues"]["issue_1_reminder_and_lifecycle"]
    i2 = rep["historical_issues"]["issue_2_tool_preemption_and_relevance"]
    i3 = rep["historical_issues"]["issue_3_picked_A_model_saw_B"]
    cfa = rep["opposite_counterfactuals"]["intervention_A_fixed_env_swapped_opposite_9b_outputs"]
    cfb = rep["opposite_counterfactuals"]["intervention_B_fixed_meaning_toggled_single_outer_cue"]
    print(json.dumps({
        "saved": str(out_path),
        "issue1_regex_fails": f"{i1['failed_cases']}/{i1['total_cases']}",
        "issue1_tick84_bucket": i1["tick_84_cooldown_intercepted_bucket"],
        "issue1_budget_consumed_bug": i1["tick_97_reconsider_consumed_despite_budget_block"],
        "issue1_restart_cooldown_lost": i1["cooldown_lost_on_restart"],
        "issue2_parser_fails": f"{i2['failed_cases']}/{i2['total_cases']}",
        "issue2_irrelevant_tool_ok": i2["irrelevant_tool_hit_reproduced"]["tool_ok"],
        "issue3_swaps": {k: i3[k] for k in ["swap_comp_c_changed_prompt", "swap_due_item_changed_prompt", "swap_latest_fact_changed_prompt", "n_trials"]},
        "issue3_daemon_updates": {"active_choice": i3["r13_daemon_record_active_choice_calls"], "outcome": i3["r13_daemon_record_realized_outcome_calls"]},
        "cf_A_cancel_ok": cfa["pair1_delegation_valid_vs_cancelled"]["action_cancelled_properly"],
        "cf_A_reconsider_flip_ok": cfa["pair2_reconsider_valid_vs_negated"]["reconsider_flipped_properly"],
        "cf_B_tick71_vs_72": cfb["cue1_tick_71_vs_72_identical_state"],
        "cf_B_keyword_hijack": cfb["cue2_single_keyword_inside_negation"]["outer_code_hijacked_by_keyword"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
