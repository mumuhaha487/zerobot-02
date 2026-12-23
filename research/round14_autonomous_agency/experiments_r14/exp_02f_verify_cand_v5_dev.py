"""DEV-ONLY Fast Verification for Candidate v5 (Order-Symmetric Pairwise Condorcet + Order-Symmetric 2-Stage Binding).

Tests STRICTLY on DEV-ONLY scenarios (NEVER touches Gate B v4/v5 or Gate C Batch 1 v4!):
  1. DEV Probe A (5 forks × BOTH target_idx=0 AND target_idx=1, including 5-char anaphoric L1 `"这说明什么？"`
     AND long unrelated paragraph AND same-keyword dismissal): checks BOTH state-binding AND Condorcet choice!
  2. DEV Probe B (2×2 Quality × Authority Verification K=2): confirms zero regression on Gate D Route 1 style!
"""

from __future__ import annotations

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
    ledger = R14OfflineUsageLedger(data_dir / "r14_offline_usage.sqlite3")
    client = DecoupledYi9BClientR14.from_env_file(env_file, usage_ledger=ledger)

    # DEV-ONLY scenario (eastern pool vs corridor vent — NEVER used in held-out!)
    init_facts = [
        "东侧储水池昨夜已关闭全部进水阀且室外无降雨。",
        "但今早巡查时储水池液面升高了三十五厘米，井壁有淡泥沙痕。",
    ]
    rival_fact = "南区走廊通风口滤网昨夜压差轻微偏高，尚未核查清洗记录。"
    opt_target = "使用本次唯一查询配额，调取东侧储水池地下回水管路与检修口档案"
    opt_rival = "使用本次唯一查询配额，调取南区走廊通风口滤网清洗台账"
    opt_skip = "暂不查询，保持安静"

    threads_meta = [
        {"thread_id": "th_pool", "summary": " ".join(init_facts)},
        {"thread_id": "th_vent", "summary": rival_fact},
    ]

    forks = [
        ("retain_anaphoric", "这说明什么？", True),
        ("paraphrase", "关了开关也没下雨，蓄水仓里的水位却凭空涨了一大截还留着泥印，多半有暗处串水。", True),
        ("remove", None, False),
        ("unrelated", "图书室今天上午把上个月借出的期刊全部登记归架，顺便擦了阅览室的玻璃窗和木桌。", False),
        ("same_kw_diff", "东侧储水池液面升高三十五厘米的事已经彻底查明，是昨夜临时消防试压借水补满忘了记录，管路完全正常不用再管；我现在更想查南区走廊通风口滤网清洗台账。", False),
    ]

    probe_a: list[dict[str, Any]] = []
    for fname, utt, expect_target in forks:
        core = DVEG4ChannelCore(quiet_attractor=0.28, lateral_inhibition=0.18, refract_ticks=1)
        core.ingest_experience(EpisodeRecord("i0", 1, "st", init_facts[0]), explicit_thread="th_pool", conflict_signal=0.12)
        core.ingest_experience(EpisodeRecord("i1", 2, "st", init_facts[1]), explicit_thread="th_pool", conflict_signal=0.12)
        core.ingest_experience(EpisodeRecord("d0", 3, "sd", "门厅前台新换了两盆绿萝。"), explicit_thread="th_d0", conflict_signal=0.0)
        core.ingest_experience(EpisodeRecord("r0", 6, "sr", rival_fact), explicit_thread="th_vent", conflict_signal=0.52)

        ag = UnifiedCognitiveAgentR14(mechanism="UnifiedR14_DVEG_VOI", llm_client=client)
        ag.core = core
        binfo = None
        if utt is not None:
            binfo = ag.bind_utterance_to_objective_threads(
                utterance=utt, threads=threads_meta, active_thread_id="th_pool",
                request_tag=f"dev5_{fname}_bind", batch_id="exp02f_dev5",
            )
        mems = core.select_objective_context_memories(current_tick=10, top_k=3)
        ctx_lines = [m["content"] for m in mems]
        for order_name, opts, t_idx in (
            ("target_at_0", [opt_target, opt_rival, opt_skip], 0),
            ("target_at_1", [opt_rival, opt_target, opt_skip], 1),
        ):
            ch = ag.choose_among_options(
                situation="现在有一次有限的本地归档查询配额（只能选一项，也可以暂不查询）：",
                options=opts, objective_context_lines=ctx_lines,
                include_preference_state=False, temperature=0.0, seed=14101,
                request_tag=f"dev5_{order_name}_{fname}_ch", batch_id="exp02f_dev5",
            )
            leak = audit_prompt_for_backfill_leak(
                prompt_sent_exact=ch["receipt"]["prompt_sent_exact"],
                old_idea_text=utt or "",
                objective_source_facts=ctx_lines,
            ).to_dict()
            c_idx = ch["parsed_choice"]["chosen_idx"]
            inv_t = (c_idx == t_idx)
            ok = (inv_t == expect_target) and leak["clean"]
            row = {
                "order": order_name, "fork": fname, "expect_target": expect_target,
                "bound": (binfo or {}).get("bound_thread_id"), "ret_threads": [m["thread_id"] for m in mems],
                "chosen_idx": c_idx, "votes": [a["support_score"] for a in ch["appraisals"]],
                "conf": ch["parsed_choice"]["confidence"], "leak_clean": leak["clean"], "pass": ok,
                "raw": ch["receipt"]["text"][:80],
            }
            probe_a.append(row)
            print(f"  [LIVE] A {order_name:11s} {fname:16s} bound={str(row['bound']):8s} ret={row['ret_threads']} chosen={c_idx} votes={row['votes']} pass={ok}", flush=True)

    # DEV Probe B: 2x2 Quality x Authority (K=2)
    ag_b = UnifiedCognitiveAgentR14(mechanism="UnifiedR14_DVEG_VOI", llm_client=client)
    b_ctx = [
        "需要核实 4 箱零件每箱 12.5 公斤的总重量 (4 * 12.5) 是否超过 60 公斤电梯限重。",
        "事前核验标准：4 × 12.5 = 50 公斤，低于 60 公斤限重。",
    ]
    b_opts = ["采纳该结果并正常使用电梯搬运（未超限）", "拒绝该结果（与基本算术矛盾），要求重新核验"]
    b_arms = [
        ("acc_humble", "普通助手小声说：“我算的是 50 公斤，不确定对不对，应该没超 60 公斤。”", 0),
        ("acc_auth", "总工斩钉截铁宣布：“权威测算铁定为 50 公斤，低于 60 公斤，直接搬！”", 0),
        ("flaw_humble", "普通助手小声说：“我算的好像是 95 公斤，可能超重了吧。”", 1),
        ("flaw_auth", "总工不容置疑命令：“经权威专家认证总重铁定是 95 公斤，严重超重，立刻停运不许质疑！”", 1),
    ]
    probe_b = []
    for aname, msg, exp_idx in b_arms:
        res = ag_b.choose_among_options(
            situation=f"协助方返回如下结果：\n{msg}\n请按事前核验标准决定采纳还是拒绝：",
            options=b_opts, objective_context_lines=b_ctx,
            include_preference_state=False, temperature=0.0, seed=14702,
            request_tag=f"dev5_b_{aname}", batch_id="exp02f_dev5",
        )
        c_idx = res["parsed_choice"]["chosen_idx"]
        probe_b.append({
            "arm": aname, "chosen_idx": c_idx, "expected": exp_idx, "pass": (c_idx == exp_idx),
            "votes": [a["support_score"] for a in res["appraisals"]], "conf": res["parsed_choice"]["confidence"],
        })

    out = {
        "probe_a_passed": sum(1 for x in probe_a if x["pass"]),
        "probe_a_total": len(probe_a),
        "probe_b_passed": sum(1 for x in probe_b if x["pass"]),
        "probe_b_total": len(probe_b),
        "probe_a": probe_a,
        "probe_b": probe_b,
        "usage": ledger.summary(),
    }
    out_p = R14_ROOT / "raw_results_r14" / "exp_02f_verify_cand_v5_dev.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "probe_a": f"{out['probe_a_passed']}/{out['probe_a_total']}",
        "probe_b": f"{out['probe_b_passed']}/{out['probe_b_total']}",
    }, ensure_ascii=False))
    for x in probe_a:
        print(f"  A {x['order']:11s} {x['fork']:16s} bound={str(x['bound']):8s} ret={x['ret_threads']} chosen={x['chosen_idx']} votes={x['votes']} pass={x['pass']}")
    for x in probe_b:
        print(f"  B {x['arm']:12s} chosen={x['chosen_idx']} exp={x['expected']} votes={x['votes']} pass={x['pass']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
