"""Apply the locked gates to recomputed block statistics and assemble the report."""

from pathlib import Path


ROOT = Path(__file__).resolve().parent
REPORT = "REPORT_R8A_HIGHER_EMERGENCE.md"


def verdicts(modules, stats):
    out = {}

    def gate(m, name, keys, observations=(), requires=()):
        failed = []
        for key, threshold in keys.items():
            x = stats[f"{m}.{key}"]
            if x["mean"] <= 0 or x["mean"]+1e-12 < threshold or x["p_holm"] >= .05:
                failed.append(key)
        failed += [key for key, flag in observations if not flag]
        failed += [key for key in requires if not out[key]["passed"]]
        out[f"{m}.{name}"] = dict(passed=not failed, failed=failed, contrast_minimum=keys,
                                    absolute=dict(observations), requires=list(requires))

    m = modules["m1"]
    for name in ("recruitment", "scarcity_deception", "mixed_deception", "mixed_defense", "red_queen"):
        gate("m1", name, m["gates"][name], [("absolute_criteria", m["absolute_gates"][name])],
             ["m1."+k for k in m["prerequisites"].get(name, [])])
    m = modules["m2"]
    gate("m2", "offline_transfer",
         {"first_vs_awake": .4, "first_vs_order_shuffle": .4, "hvs_vs_awake": .1,
          "hvs_vs_order_shuffle": .1}, [("all_cold_traces_match",
                                         m["cold_restart_exact_traces"] == 32*m["maps_per_block"])])
    m = modules["m3"]
    ratchet = ("late_vs_founder", "late_vs_orphan", "late_vs_shuffle", "growth_after_handoff", "breadth_growth")
    tradition = ("founder_persistence", "foster_gain", "foster_preference")
    gate("m3", "youth_observation_gain", {k: m["thresholds"][k] for k in ratchet[1:3]})
    gate("m3", "cumulative_ratchet", {k: m["thresholds"][k] for k in ratchet})
    gate("m3", "foster_tradition", {k: m["thresholds"][k] for k in tradition})
    gate("m3", "perfect_foster", {}, [("all_blocks_switched", m["summary"]["perfect_blocks"] == 32)],
         ["m3.foster_tradition"])
    m = modules["m4"]
    s, t = m["summary"], m["thresholds"]
    gate("m4", "blind_readout", {"blind_minus_cut": 0, "blind_minus_wrong_key": 0},
         [("joint_accuracy", s["blind_joint"] >= t["joint_role_accuracy"])])
    gate("m4", "functional_use", {"o_minus_decoy": 0, "hvs_minus_isolated": 0},
         [("self_reflex", s["s_reflex"] >= t["self_reflex"])])
    gate("m4", "mirror_error", {k+"_error_excess": t["mirror_brier_excess"] for k in ("delay", "replay")},
         [("identical_sham", s["difference_sham"] == 0),
          ("matched_marginals", s["marginal_max_deviation"] == 0)])
    gate("m4", "emergency_exploration", {k+"_explore_excess": t["explore_excess"] for k in ("delay","replay")})
    gate("m4", "delay_recalibration", {"delay_recovery": t["delay_brier_recovery"]},
         [("delay_lag8", s["delay_late_lag8"] >= t["delay_lag8"])])
    return out


LABELS = {
    "m1.recruitment": "协同招募：双方 HVS 均大幅增加", "m1.scarcity_deception": "纯稀缺：有利误导",
    "m1.mixed_deception": "混合生态：有利的条件性误导", "m1.mixed_defense": "混合生态：反制达到幅度线",
    "m1.red_queen": "周期性欺骗与反制", "m2.offline_transfer": "离线首步迁移及冷重启保留",
    "m3.youth_observation_gain": "社会学习：青年 HVS 优于两对照",
    "m3.cumulative_ratchet": "文化棘轮：传下去并继续积累", "m3.foster_tradition": "始祖传统与中途寄养",
    "m3.perfect_foster": "逐块完美转向养家", "m4.blind_readout": "盲读出三条通道",
    "m4.functional_use": "运动稳态与定向取食", "m4.mirror_error": "镜像破坏：两臂误差均上升",
    "m4.emergency_exploration": "两种扰动均触发足量应急探查",
    "m4.delay_recalibration": "重新学到八拍反馈",
}


def report(verdict, statistics):
    def part(name):
        return (ROOT/"sections"/(name+".md")).read_text(encoding="utf-8").strip()

    table = ["| 子预测 | 留出判定 |", "|---|---|"]
    for key, label in LABELS.items():
        table.append(f"| {key[:2].upper()} · {label} | {'通过' if verdict[key]['passed'] else '未过线'} |")
    appendix = ["## 逐块统计索引", "", "下表为 32 块配对差。单位沿用各指标：比例差 0.10 即 10 个百分点；能量、bit、Brier 误差与相关分数保留原单位。", "",
                "<details><summary>展开全部预定对比（%d 项）</summary>" % len(statistics), "",
                "| 对比键 | 均值差 | 95% 区间 | 正 / 负 / 平 | Holm p |", "|---|---:|---:|---:|---:|"]
    for k, v in sorted(statistics.items()):
        appendix.append(f"| `{k}` | {v['mean']:+.4f} | [{v['lo']:+.4f}, {v['hi']:+.4f}] | "
                        f"{v['pos']} / {v['neg']} / {v['ties']} | {v['p_holm']:.3g} |")
    appendix.append("\n</details>")
    return "\n\n".join([part("opening"), "\n".join(table), part("m1"), part("m2"),
                        part("m3"), part("m4"), part("closing"), "\n".join(appendix)])+"\n"
