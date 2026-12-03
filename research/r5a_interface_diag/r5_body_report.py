"""Render the T1/T3 section from verified numerical outputs."""
import json
from pathlib import Path


ARM_NAMES = {
    "A_fusion":"A：感知 × 身体",
    "A_no_body":"A：同超参去身体",
    "B_no_body":"B：无身体",
    "B_text":"B：身体文字",
    "B_prefix":"B：连续四槽",
    "B_neutral":"B：固定四槽",
}


def read(p):
    return json.loads(p.read_bytes())


def ci(v):
    return f"{v['mean']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]"


def section(out):
    d = Path(out)
    lines = ["## T1 / T3：模型在用身体，还是只对前缀起反应？", "",
             "T1 每个场景换两次电量，T3 每个场景换两组四维身体状态。模型应在身体确实改变最优动作时换动作，在其余场景保持原动作。HVS 是所选动作的实际平均效用，越高越好。",
             "",
             "**读出与留出。** 两档模型都冻结，使用无系统词、零思考的原生用户槽。A 仅在训练世界的无身体隐态上做 PCA，取连续主成分；这些坐标由数据决定，没有输入契约类型、目标轴或阈值等标准答案字段。把感知坐标、身体和两者的逐项乘积交给岭回归，身体在 T1 只有电量一维，在 T3 有四维。A 的去身体对照用相同秩和惩罚重新拟合。",
             "",
             "B 将身体原值写成准确文字，或在用户槽开头插入原 R4 的四个连续嵌入槽；另设无身体、固定四槽两组对照。固定四槽编码训练身体均值，对每条题保持不变；它与真实四槽位置、长度相同。B 四臂各自在训练隐态上拟合 PCA 和线性头，采用同一个秩和惩罚。"
             "每个任务的 16 个训练世界分为四折，整世界留出，每折重新计算投影、缩放和头；从秩 2/4/8/16/32 和岭惩罚 0.25/1/4 选参。A 按自身、B 按四臂平均的折外 HVS 择优，平手按 BA、低秩、强惩罚排序。最后在全部训练世界重拟合，才计算 24 个新世界的成绩。", ""]
    for t, name in (("T1","夜间庇护"), ("T3","四维状态")):
        rr = {m:read(d/m/f"{t}_body.json") for m in ("2b","4b")}
        ceil = rr["2b"]["oracle"]
        den = ceil["theoretical_body_hvs"]
        n = rr["2b"]["arms"]["A_fusion"]["n"]
        worlds = rr["2b"]["contrasts"]["B_prefix-minus-B_neutral"]["hvs"]["blocks"]
        assert len(rr["4b"]["rows"]) == n and rr["4b"]["oracle"] == ceil and worlds == 24
        lines += [f"### {t}：{name}", "",
                  f"留出 {n} 次；若已完全理解语言，无身体能得 {ceil['no_body']['hvs']:.4f} HVS，加身体可达 {ceil['full']['hvs']:.4f}，理论差为 **{den:+.4f}**。表中“应翻正确”要求两侧动作均正确；“误翻”只数最优动作相同却改了动作的场景。", "",
                  "| 接口 | 2B HVS | 2B 应翻正确 | 2B 误翻 | 4B HVS | 4B 应翻正确 | 4B 误翻 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for a,title in ARM_NAMES.items():
            terms = []
            for m in ("2b","4b"):
                stats = rr[m]["arms"][a]
                terms += [f"{stats['hvs']:.4f}", f"{stats['should_correct_flip']}/{stats['should']}",
                          f"{stats['false_flip']}/{stats['invariant']}"]
            lines.append(f"| {title} | " + " | ".join(terms)+" |")
        lines += ["", "下表差值按同一批世界配对，方括号为整世界重采样 10,000 次的 95% 区间。百分比以本任务理论差为分母，是相对两个实际读出之差的量级；负值表示加身体后退步。", "",
                  "| 测量 | 2B 配对 HVS 差 | 相对理论差 | 4B 配对 HVS 差 | 相对理论差 |",
                  "|---|---:|---:|---:|---:|"]
        for key,title in (("A_fusion-minus-A_no_body","A：加身体 − 同超参去身体"),
                          ("B_text-minus-B_no_body","B：身体文字 − 无身体"),
                          ("B_prefix-minus-B_no_body","B：真实四槽 − 无身体"),
                          ("B_prefix-minus-B_neutral","B：真实四槽 − 固定四槽"),
                          ("B_neutral-minus-B_no_body","B：固定四槽 − 无身体")):
            terms = []
            for m in ("2b","4b"):
                v = rr[m]["contrasts"][key]["hvs"]
                terms += [ci(v), f"{100*v['mean']/den:+.1f}%"]
            lines.append(f"| {title} | " + " | ".join(terms)+" |")
        conclusions = []
        params = []
        for m,label in (("2b","2B"), ("4b","4B")):
            selected = rr[m]["selected"]
            params.append(f"{label} 的 A={selected['A']['rank']}/{selected['A']['penalty']:g}，"
                          f"B={selected['B']['rank']}/{selected['B']['penalty']:g}")
            v = rr[m]["contrasts"]["B_prefix-minus-B_neutral"]["hvs"]
            a = rr[m]["contrasts"]["A_fusion-minus-A_no_body"]["hvs"]
            ap = "显示正收益" if a["lo"] > 0 else ("显示负收益" if a["hi"] < 0 else "未分辨出净收益")
            bp = ("真实身体优于固定槽" if v["lo"] > 0 else
                  "真实身体低于固定槽" if v["hi"] < 0 else "真实身体与固定槽的差异未分清")
            conclusions.append(f"{label} 的 A {ap}，B {bp}")
        lines += ["", "**留出判断：** " + "；".join(conclusions)+"。固定四槽不携带试次间的身体差异，它与无身体之间的差值不能算作读到了身体。",
                  "", "训练选中秩/惩罚："+"；".join(params)+"。", ""]
    return "\n".join(lines).strip()+"\n"
