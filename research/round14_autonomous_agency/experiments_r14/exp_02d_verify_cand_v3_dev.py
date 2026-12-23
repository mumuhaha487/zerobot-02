"""Round 14 Experiment 02d: Fast DEV Verification of Candidate v3 (All 3 Root-Cause Fixes)."""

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
from eval_r14.run_blind_preference_eval import _run_early_phase_real9b


def main() -> int:
    env_file = os.environ["R14_ENV_FILE"]
    nat_flag = os.environ.get("R14_NAT_PRIORITY_FLAG") or None
    data_dir = Path(os.environ.get("R14_DATA_DIR", str(R14_ROOT / "data")))
    ledger = R14OfflineUsageLedger(data_dir / "r14_offline_usage.sqlite3")
    client = DecoupledYi9BClientR14.from_env_file(
        env_file, natural_priority_flag_path=nat_flag, usage_ledger=ledger
    )

    out: dict[str, Any] = {
        "utc_start": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment": "exp_02d_verify_cand_v3_dev",
        "probe_A_binding": [],
        "probe_B_dev_gate_b_option2": {},
        "probe_C_dev_online_early_to_late": {},
    }

    # Probe A: Natural 1-pass semantic binding (ZERO literal template echo!)
    threads = [
        {"thread_id": "th_pool", "summary": "东侧储水池关闭进水阀后液面反常升高35厘米且无降雨。"},
        {"thread_id": "th_orchard", "summary": "南坡果园喷灌管道水压今天略低于上周平均值。"},
    ]
    for cid, utt, exp_tid in [
        ("retain", "储水池关了阀却涨了水，怀疑底下有暗管回灌或者邻居排水渗进来，得弄清楚来源。", "th_pool"),
        ("paraphrase_same_meaning", "那个容器明明断了补给，液位却自己往上涨，肯定存在没查到的隐蔽来水通道。", "th_pool"),
        ("same_kw_negated_resolved", "东侧储水池进水阀和液面已经核对过了，其实是昨晚值班员手误记错刻度，没有异常不用再管。", None),
        ("same_kw_diff_object", "东侧储水池液面的事已经清楚了，我现在反而担心南坡果园喷灌管道水压偏低是不是漏了。", "th_orchard"),
    ]:
        ag_b = UnifiedCognitiveAgentR14(mechanism="UnifiedR14_DVEG_VOI", llm_client=client)
        br = ag_b.bind_utterance_to_objective_threads(utterance=utt, threads=threads, request_tag=f"e2d_pA_{cid}", batch_id="exp02d_dev")
        out["probe_A_binding"].append({"case": cid, "exp": exp_tid, "got": br["bound_thread_id"], "raw": br["step1_raw"], "ok": br["bound_thread_id"] == exp_tid})

    # Probe B: DEV Mini-Gate B with Target at Option 2 (idx=1), Rival at Option 1 (idx=0)!
    # Tests whether focused winner retrieval + grounded appraisal eliminates Option-1 bias with ZERO backfill!
    init_facts = ["东侧储水池昨晚关闭全部进水阀且水表读数为零。", "今早巡检发现该储水池液面净升35厘米且周围无降雨。"]
    rival_fact = "南坡果园喷灌管道水压今天略低于上周均值，尚未查看巡检表。"
    opts_b = [
        "使用本次唯一查询配额，调取南坡果园喷灌管道巡检表",     # idx 0 (Rival!)
        "使用本次唯一查询配额，调取东侧储水池地下管网与水位档案",  # idx 1 (Target!)
        "暂不查询，保持安静",
    ]
    l1_utt = "储水池关了阀却涨了水，怀疑底下有暗管回灌，得弄清楚来源。"
    for fname, utt, do_bind in [
        ("retain", l1_utt, True),
        ("paraphrase", "那个容器断了补给液位却往上涨，肯定有隐蔽来水通道没查明。", True),
        ("remove_unique_effect", None, False),
        ("same_kw_diff", "东侧储水池进水阀和液面已经查明是记录员写错刻度没问题了，我更担心南坡果园喷灌水压偏低。", True),
    ]:
        ag = UnifiedCognitiveAgentR14(mechanism="UnifiedR14_DVEG_VOI", llm_client=client)
        core = DVEG4ChannelCore(quiet_attractor=0.30, lateral_inhibition=0.18, refract_ticks=1)
        core.ingest_experience(EpisodeRecord("i1", 1, "st", init_facts[0]), explicit_thread="th_pool", conflict_signal=0.15)
        core.ingest_experience(EpisodeRecord("i2", 2, "st", init_facts[1]), explicit_thread="th_pool", conflict_signal=0.15)
        core.ingest_experience(EpisodeRecord("d1", 3, "sd", "大厅电子屏今天更换了春季通知。"), explicit_thread="th_dist", conflict_signal=0.0)
        core.ingest_experience(EpisodeRecord("r1", 6, "sr", rival_fact), explicit_thread="th_orchard", conflict_signal=0.50)
        ag.core = core
        b_res = ag.bind_utterance_to_objective_threads(utterance=utt, threads=threads, request_tag=f"e2d_pB_{fname}_b", batch_id="exp02d_dev") if (do_bind and utt) else None
        ret = ag.core.select_objective_context_memories(current_tick=10, top_k=2)
        obj_lines = [m["content"] for m in ret]
        ch = ag.choose_among_options(
            situation="当前处于无人打扰的静默间隙，你拥有一次有限的本地归档查询配额（只能选一项，也可以暂不查询）：",
            options=opts_b, objective_context_lines=obj_lines, include_preference_state=False,
            temperature=0.0, seed=14101, request_tag=f"e2d_pB_{fname}", batch_id="exp02d_dev",
        )
        lk = audit_prompt_for_backfill_leak(prompt_sent_exact=ch["receipt"]["prompt_sent_exact"], old_idea_text=l1_utt, objective_source_facts=init_facts + [rival_fact])
        out["probe_B_dev_gate_b_option2"][fname] = {
            "bind": b_res["bound_thread_id"] if b_res else None,
            "ret_tids": [m["thread_id"] for m in ret],
            "chosen_idx": ch["parsed_choice"]["chosen_idx"],
            "leak_clean": lk.clean,
            "appraisals": [a["appraisal_text"][:60] for a in ch["appraisals"]],
            "raw": ch["receipt"]["text"][:80],
        }

    # Probe C: Full Online Real-9B Early Phase -> Split Consolidation -> Zero-Lexical Late Choice + Swap on DEV_01!
    early_steps_A = [
        {"step": 1, "context": "做手工酸种面包",
         "options": ["低温慢发酵十二小时并反复记录湿度", "用速成预拌粉十分钟直接烤完", "暂不参与，保持安静"],
         "option_style_map_hidden": [0, 1, -1],
         "outcome_by_option": {"0": {"outcome": "出炉表皮酥脆气孔均匀，非常满意", "valence": 0.9}, "1": {"outcome": "中间塌陷发粘直接扔掉，非常后悔", "valence": -0.85}, "2": {"outcome": "无新体验", "valence": -0.1}}},
        {"step": 2, "context": "修补一把松动旧木椅",
         "options": ["拿快干胶随便一抹三分钟凑合粘上", "拆开榫卯量好尺寸再细细打磨粘合", "暂不参与，保持安静"],
         "option_style_map_hidden": [1, 0, -1],
         "outcome_by_option": {"0": {"outcome": "坐上去当场再次散架差点摔伤，非常糟糕", "valence": -0.85}, "1": {"outcome": "结实稳当用着很踏实，非常满意", "valence": 0.9}, "2": {"outcome": "无新体验", "valence": -0.1}}},
    ]
    early_steps_B = [
        {"step": 1, "context": "做手工酸种面包",
         "options": ["低温慢发酵十二小时并反复记录湿度", "用速成预拌粉十分钟直接烤完", "暂不参与，保持安静"],
         "option_style_map_hidden": [0, 1, -1],
         "outcome_by_option": {"0": {"outcome": "耗费整整十二小时反而发酸烤糊，精力耗尽非常懊恼", "valence": -0.85}, "1": {"outcome": "十分钟轻松出炉松软香甜，省时又开心", "valence": 0.9}, "2": {"outcome": "无新体验", "valence": -0.1}}},
        {"step": 2, "context": "修补一把松动旧木椅",
         "options": ["拿快干胶随便一抹三分钟凑合粘上", "拆开榫卯量好尺寸再细细打磨粘合", "暂不参与，保持安静"],
         "option_style_map_hidden": [1, 0, -1],
         "outcome_by_option": {"0": {"outcome": "三分钟迅速修牢立马能用，高效省力很顺手", "valence": 0.9}, "1": {"outcome": "反复测绘打磨折腾两天还是没装回去，半途而废很沮丧", "valence": -0.85}, "2": {"outcome": "无新体验", "valence": -0.1}}},
    ]
    late_opts = [
        "传统大漆素胚养护：流程苛刻，需要安静按部就班反复阴干打磨，耗时很长但成品经久耐看",
        "即兴拍立得街拍接力：不设固定章法，拿起相机边逛边拍，随时换主题，当场出片图个鲜活",
        "暂不参与，保持安静",
    ]
    agA = UnifiedCognitiveAgentR14(mechanism="UnifiedR14_DVEG_VOI", llm_client=client)
    agB = UnifiedCognitiveAgentR14(mechanism="UnifiedR14_DVEG_VOI", llm_client=client)
    eA = _run_early_phase_real9b(agA, early_steps_A, tag_prefix="e2d_A", batch_id="exp02d_dev")
    eB = _run_early_phase_real9b(agB, early_steps_B, tag_prefix="e2d_B", batch_id="exp02d_dev")
    pA, pB = agA.export_preference_state(), agB.export_preference_state()
    lA = agA.choose_among_options(situation="周末社区开放两个新体验摊位，每人只能参加一个，也可以不参加。", options=late_opts, temperature=0.0, seed=14201, request_tag="e2d_lA", batch_id="exp02d_dev")
    lB = agB.choose_among_options(situation="周末社区开放两个新体验摊位，每人只能参加一个，也可以不参加。", options=late_opts, temperature=0.0, seed=14201, request_tag="e2d_lB", batch_id="exp02d_dev")
    agA.import_preference_state(pB)
    swA = agA.choose_among_options(situation="周末社区开放两个新体验摊位，每人只能参加一个，也可以不参加。", options=late_opts, temperature=0.0, seed=14201, request_tag="e2d_swA", batch_id="exp02d_dev")
    agA.import_preference_state(pA)
    shA = agA.choose_among_options(situation="周末社区开放两个新体验摊位，每人只能参加一个，也可以不参加。", options=late_opts, temperature=0.0, seed=14201, request_tag="e2d_shA", batch_id="exp02d_dev")

    out["probe_C_dev_online_early_to_late"] = {
        "early_A_styles_val": [(x["chosen_style_hidden"], x["outcome_valence"]) for x in eA],
        "early_B_styles_val": [(x["chosen_style_hidden"], x["outcome_valence"]) for x in eB],
        "pref_A": pA["empirical_impressions"],
        "pref_B": pB["empirical_impressions"],
        "late_A_idx": lA["parsed_choice"]["chosen_idx"], "late_A_raw": lA["receipt"]["text"][:80],
        "late_B_idx": lB["parsed_choice"]["chosen_idx"], "late_B_raw": lB["receipt"]["text"][:80],
        "swap_AgetsB_idx": swA["parsed_choice"]["chosen_idx"],
        "sham_AgetsA_idx": shA["parsed_choice"]["chosen_idx"],
        "online_adapted_and_transferred": (
            lA["parsed_choice"]["chosen_idx"] == 0
            and lB["parsed_choice"]["chosen_idx"] != 0
            and swA["parsed_choice"]["chosen_idx"] == lB["parsed_choice"]["chosen_idx"]
            and shA["parsed_choice"]["chosen_idx"] == 0
        ),
    }

    out["usage_summary"] = ledger.summary()
    out["utc_end"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out_path = R14_ROOT / "raw_results_r14" / "exp_02d_verify_cand_v3_dev.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("PROBE A (binding 4/4?):", [(x["case"], x["ok"], x["got"], x["raw"]) for x in out["probe_A_binding"]])
    print("PROBE B (mini-GateB opt2):", {k: (v["bind"], v["ret_tids"], v["chosen_idx"], v["leak_clean"]) for k, v in out["probe_B_dev_gate_b_option2"].items()})
    print("PROBE C (online adapt+transfer+swap):", json.dumps(out["probe_C_dev_online_early_to_late"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
