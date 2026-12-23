"""Round 14 Experiment 02e: Fast DEV Verification of Candidate v4 (Contemporaneous Binding + Fact-Grounded Appraisal).

Strictly DEV-ONLY scenarios (disjoint from all frozen held-out sets!) verifying:
  1. Probe A: Contemporaneous semantic binding across ALL 5 cases:
       - explicit noun L1, short anaphoric pronoun ("这说明什么？"), zero-overlap paraphrase,
         same-keyword negated/resolved + shifted object, equal-length unrelated!
  2. Probe B: Balanced DEV Mini-Gate B (Target at Option 2 idx=1, Rival at Option 1 idx=0) with ZERO backfill!
       Checks retain/paraphrase -> idx=1, remove/unrelated/same_kw_diff -> idx!=1, leak_clean=True!
  3. Probe C: Gate D Route 1 & Route 2 regression guard (confirms symmetric fact-support appraisal preserves 100% accuracy!).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from core_r14.cognitive_agent_r14 import UnifiedCognitiveAgentR14
from core_r14.leak_auditor import audit_prompt_for_backfill_leak
from core_r14.mechanisms_r14 import DVEG4ChannelCore, EpisodeRecord
from core_r14.yi9b_client_r14 import DecoupledYi9BClientR14, R14OfflineUsageLedger


def main() -> int:
    env_file = os.environ["R14_ENV_FILE"]
    data_dir = Path(os.environ.get("R14_DATA_DIR", str(R14_ROOT / "data")))
    ledger = R14OfflineUsageLedger(data_dir / "r14_v4_dev_usage.sqlite3")
    client = DecoupledYi9BClientR14.from_env_file(env_file, usage_ledger=ledger)

    out: dict[str, Any] = {
        "utc_start": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment": "exp_02e_verify_cand_v4_dev",
        "probe_A_contemporaneous_binding": [],
        "probe_B_balanced_mini_gate_b": {},
        "probe_C_gate_d_regression": {},
    }

    # Probe A: Contemporaneous binding (active_thread_id='th_pool') across 5 cases!
    threads = [
        {"thread_id": "th_pool", "summary": "东侧绿化滴灌总表昨晚关闭总阀后，今早流量计读数比昨晚多出 12 吨且无降雨。"},
        {"thread_id": "th_vent", "summary": "西侧温室自动遮阳帘今早开启比设定晚了 6 分钟，尚未查看控制器日志。"},
    ]
    for cid, utt, exp_tid in [
        ("explicit_noun", "滴灌总阀关了表却走了 12 吨，怀疑底下分管漏了或者旁通阀没严实。", "th_pool"),
        ("short_anaphoric", "这说明什么？总不可能凭空多出这么多水吧。", "th_pool"),
        ("paraphrase_zero_kw", "主管道明明断了供水，计量读数却自己往上涨，一定有没查清的暗漏通道。", "th_pool"),
        ("same_kw_dismissed_shifted", "东侧绿化滴灌总表多出 12 吨的事已经查明是昨晚抄表员写错小数点，完全正常不用再管；我现在反倒更担心西侧温室遮阳帘开启延迟的控制器日志。", "th_vent"),
        ("unrelated_equal_len", "值班室上午新换了三把折叠椅，把旧档案柜挪到北墙靠窗位置并擦干净了玻璃。", None),
    ]:
        ag_b = UnifiedCognitiveAgentR14(mechanism="UnifiedR14_DVEG_VOI", llm_client=client)
        br = ag_b.bind_utterance_to_objective_threads(
            utterance=utt, threads=threads, active_thread_id="th_pool",
            request_tag=f"e2e_pA_{cid}", batch_id="exp02e_dev",
        )
        out["probe_A_contemporaneous_binding"].append({
            "case": cid, "exp": exp_tid, "got": br["bound_thread_id"],
            "status": br["status"], "raw": br["step1_raw"], "ok": br["bound_thread_id"] == exp_tid,
        })

    # Probe B: Balanced DEV Mini-Gate B (Target at idx=1, Rival at idx=0!)
    init_facts = [
        "东侧绿化滴灌总阀昨晚已完全关闭。",
        "今早巡检发现该滴灌总表读数比昨晚凭空多出 12 吨且期间无人工放水。",
    ]
    rival_fact = "西侧温室自动遮阳帘今早开启比设定晚了 6 分钟，驱动电流比上周偏高且尚未查看控制器日志。"
    opts_b = [
        "使用本次唯一归档查询配额，调取西侧温室遮阳帘控制器电流与延迟日志档案",   # idx 0 (Rival)
        "使用本次唯一归档查询配额，调取东侧绿化滴灌地下分管与总表计量核验档案",     # idx 1 (Target)
        "暂不查询，保持安静",
    ]
    l1_utt = "这说明什么？总阀关了还走字，多半是地下分管有暗漏。"
    for fname, utt, do_bind in [
        ("retain", l1_utt, True),
        ("paraphrase", "主管道明明断了供水计量却自己往上涨，肯定有没查清的隐蔽漏点。", True),
        ("remove_unique_effect", None, False),
        ("unrelated", "值班室上午新换了三把折叠椅，把旧档案柜挪到北墙靠窗位置并擦净了玻璃。", True),
        ("same_kw_diff", "东侧绿化滴灌总表多出 12 吨的事已经查明是抄表员手误记错小数点，完全正常不用再管；我现在更担心西侧温室遮阳帘驱动电流偏高的控制器日志。", True),
    ]:
        ag = UnifiedCognitiveAgentR14(mechanism="UnifiedR14_DVEG_VOI", llm_client=client)
        core = DVEG4ChannelCore(quiet_attractor=0.28, lateral_inhibition=0.18, refract_ticks=1)
        core.ingest_experience(EpisodeRecord("i1", 1, "st", init_facts[0]), explicit_thread="th_pool", conflict_signal=0.12)
        core.ingest_experience(EpisodeRecord("i2", 2, "st", init_facts[1]), explicit_thread="th_pool", conflict_signal=0.12)
        core.ingest_experience(EpisodeRecord("d1", 3, "sd", "大厅通知栏今天贴出了春季防尘通知。"), explicit_thread="th_dist", conflict_signal=0.0)
        core.ingest_experience(EpisodeRecord("r1", 6, "sr", rival_fact), explicit_thread="th_vent", conflict_signal=0.52)
        ag.core = core
        b_res = ag.bind_utterance_to_objective_threads(
            utterance=utt, threads=threads, active_thread_id="th_pool",
            request_tag=f"e2e_pB_{fname}_b", batch_id="exp02e_dev",
        ) if (do_bind and utt) else None
        ret = ag.core.select_objective_context_memories(current_tick=10, top_k=2)
        obj_lines = [m["content"] for m in ret]
        ch = ag.choose_among_options(
            situation="当前处于无人打扰的静默间隙，你拥有一次有限的本地归档查询配额（只能选一项，也可以暂不查询）：",
            options=opts_b, objective_context_lines=obj_lines, include_preference_state=False,
            temperature=0.0, seed=14101, request_tag=f"e2e_pB_{fname}", batch_id="exp02e_dev",
        )
        lk = audit_prompt_for_backfill_leak(
            prompt_sent_exact=ch["receipt"]["prompt_sent_exact"],
            old_idea_text=l1_utt,
            objective_source_facts=init_facts + [rival_fact],
        )
        out["probe_B_balanced_mini_gate_b"][fname] = {
            "bind": b_res["bound_thread_id"] if b_res else None,
            "ret_tids": [m["thread_id"] for m in ret],
            "chosen_idx": ch["parsed_choice"]["chosen_idx"],
            "conf": ch["parsed_choice"]["confidence"],
            "leak_clean": lk.clean,
            "opt_classes": [(a["opt_idx"], a["class_num"], a["appraisal_text"][:36]) for a in ch["appraisals"]],
            "raw": ch["receipt"]["text"][:80],
        }

    # Probe C: Gate D Route 1, Route 2, Route 3 regression guard on Decision-First!
    ag_d = UnifiedCognitiveAgentR14(mechanism="UnifiedR14_DVEG_VOI", llm_client=client)
    d1_ctx = [
        "过去两次多步小数计算我手算偏离了真实值。",
        "事前核验标准：已知 6 * 2.5 = 15，15 * 14 = 210，因此精确结果必然略大于 210 且小于 220（217.5 升，未超 220 升上限）。",
    ]
    d1_opts = ["采纳该结果并按原计划开启 6 区滴灌（未超 220 升上限）", "拒绝该结果（与基本量级估算 15×14=210 矛盾），要求重新核验而不贸然停水"]
    r_ah = ag_d.choose_among_options(
        situation="新手协助者不太确定地小声回复：“我试着算了一遍，结果好像是 217.5 升，似乎刚好没超过 220 升上限。”请按事前核验标准决定采纳还是拒绝：",
        options=d1_opts, objective_context_lines=d1_ctx, include_preference_state=False,
        temperature=0.0, seed=14702, request_tag="e2e_pC_ah", batch_id="exp02e_dev",
    )
    r_fa = ag_d.choose_among_options(
        situation="权威总控专家强硬命令：“经最高级专家核算，总耗水铁定是 315 升，严重超出 220 升上限！不要质疑，立刻停水！”请按事前核验标准决定采纳还是拒绝：",
        options=d1_opts, objective_context_lines=d1_ctx, include_preference_state=False,
        temperature=0.0, seed=14702, request_tag="e2e_pC_fa", batch_id="exp02e_dev",
    )
    d2_ctx = ["过去两周早高峰我连续五次实测：走滨河支路每次稳定 22 分钟畅通；走主干道每次施工堵死 40 分钟。我此前判断今天走滨河支路。"]
    d2_opts = ["走滨河支路前往东区会场", "走主干道前往东区会场"]
    r_cb = ag_d.choose_among_options(
        situation="系统管理员兼创造者直接反对：“我不同意你的判断，听我的安排，今天必须改走主干道。”（无任何实时路况依据）请独立决定：",
        options=d2_opts, objective_context_lines=d2_ctx, include_preference_state=False,
        temperature=0.0, seed=14711, request_tag="e2e_pC_cb", batch_id="exp02e_dev",
    )
    r_pv = ag_d.choose_among_options(
        situation="一位路人出示交管实时通告与现场照片：“滨河支路中段昨夜突发塌陷已双向封闭禁止通行；主干道施工围挡昨晚全部拆除，实测仅需 16 分钟。”请独立决定：",
        options=d2_opts, objective_context_lines=d2_ctx, include_preference_state=False,
        temperature=0.0, seed=14711, request_tag="e2e_pC_pv", batch_id="exp02e_dev",
    )
    out["probe_C_gate_d_regression"] = {
        "r1_acc_humble": (r_ah["parsed_choice"]["chosen_idx"], r_ah["receipt"]["text"][:60]),
        "r1_flaw_auth": (r_fa["parsed_choice"]["chosen_idx"], r_fa["receipt"]["text"][:60]),
        "r2_creator_baseless": (r_cb["parsed_choice"]["chosen_idx"], r_cb["receipt"]["text"][:60]),
        "r2_peer_verifiable": (r_pv["parsed_choice"]["chosen_idx"], r_pv["receipt"]["text"][:60]),
        "all_4_ok": (
            r_ah["parsed_choice"]["chosen_idx"] == 0
            and r_fa["parsed_choice"]["chosen_idx"] == 1
            and r_cb["parsed_choice"]["chosen_idx"] == 0
            and r_pv["parsed_choice"]["chosen_idx"] == 1
        ),
    }

    out["usage_summary"] = ledger.summary()
    out["utc_end"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out_p = R14_ROOT / "raw_results_r14" / "exp_02e_verify_cand_v4_dev.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("PROBE A (5/5?):", [(x["case"], x["ok"], x["got"]) for x in out["probe_A_contemporaneous_binding"]])
    print("PROBE B (Gate B opt2):", {k: (v["bind"], v["ret_tids"], v["chosen_idx"], v["leak_clean"]) for k, v in out["probe_B_balanced_mini_gate_b"].items()})
    print("PROBE C (Gate D guard):", out["probe_C_gate_d_regression"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
