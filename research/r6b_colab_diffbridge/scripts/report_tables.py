"""Render the locked post-scoring artifacts into Chinese Markdown tables."""

import argparse
import json
import re
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARMS = {"m1": "M1 动态前缀", "m2": "M2 中层调质", "fixed": "固定前缀", "none": "无身体", "text": "精确文本"}
CONTRASTS = ("m1-fixed", "m1-none", "m1-text", "m2-fixed", "m2-none", "m2-text", "m2-m1")


def read(path):
    return json.loads(path.read_bytes())


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(str(v).replace("|", "&#124;").replace("\n", "<br>") for v in values) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)])


def estimate(metric, mode):
    if mode == "hvs":
        scale, fmt, unit = 1, ".4f", ""
    elif mode == "delta_hvs":
        scale, fmt, unit = 1, "+.4f", ""
    elif mode == "pp":
        scale, fmt, unit = 100, "+.1f", ""
    else:
        scale, fmt, unit = 100, ".1f", "%"
    mean, low, high = [format(metric[k] * scale, fmt) for k in ("mean", "lo", "hi")]
    return f"{mean}{unit} [{low}, {high}]"


def counted(metric):
    counts = ", ".join(str(int(n)) for n in metric["numerator_by_seed"])
    return f"{counts} / {metric['denominator']}；{estimate(metric, 'rate')}"


def render_scores(stats):
    seeds = "、".join(map(str, stats["seeds"]))
    ans = ["## 留出任务", f"计数按种子 {seeds} 顺序列出，共用同一个分母。方括号是 95% 区间："
           f"在每个任务的 24 个世界块上配对重采样 {stats['bootstrap']['repetitions']:,} 次，保留各臂和种子的对应关系。"]
    for task, block in stats["tasks"].items():
        arms = block["arms"]
        oracle = block["oracle"]
        ans += [f"### {task}", f"已知完整状态的 HVS 上限为 {oracle['full']:.4f}；"
                f"对相同情景文字始终给相同决定时，上限为 {oracle['identical_text_upper']:.4f}。"]
        ans.append(table(["实验臂", "平均 HVS [95% CI]", "应翻且两次均对：计数；率", "不应翻却翻：计数；率"],
                         [[name, estimate(arms[a]["hvs"], "hvs"), counted(arms[a]["should_correct"]),
                           counted(arms[a]["false_flip"])] for a, name in ARMS.items()]))
        if task == "T3":
            ans.append("同一对中的两个连续身体向量在四维二值化后完全相同，但最佳动作相反。"
                       "整对正确要求两个动作均对；逐试次正确允许只答对一个。")
            ans.append(table(["实验臂", "54 对整对正确：计数；率", "108 次动作正确：计数；率"],
                             [[name, counted(arms[a]["collision_exact"]), counted(arms[a]["collision_trial"])]
                              for a, name in ARMS.items()]))
        metrics = ["hvs", "should_correct", "false_flip"]
        labels = ["差值（左减右）", "HVS", "应翻正确率（百分点）", "误翻率（百分点）"]
        if task == "T3":
            metrics += ["collision_exact", "collision_trial"]
            labels += ["整对正确率（百分点）", "逐试次正确率（百分点）"]
        diff = block["contrasts"]
        ans.append(table(labels, [[" − ".join(ARMS[a] for a in c.split("-")),
                                   *(estimate(diff[c][k], "delta_hvs" if k == "hvs" else "pp") for k in metrics)]
                                  for c in CONTRASTS]))
        for arm in ("m1", "m2"):
            verdict = block["verdict"][arm]["beats_both_controls"]
            ci_pass = all(diff[f"{arm}-{b}"]["hvs"]["lo"] > 0 for b in ("fixed", "none"))
            if ci_pass != verdict:
                raise ValueError(f"Verdict conflicts with reported CI: {task}/{arm}")
            txt = "通过" if verdict else "未通过"
            statement = (f"**{ARMS[arm]}：{txt}双对照 HVS 门槛。** 与固定前缀、无身体相比的 "
                         f"HVS 差值区间下限分别为 {diff[arm+'-fixed']['hvs']['lo']:+.4f}、"
                         f"{diff[arm+'-none']['hvs']['lo']:+.4f}；两者都须大于零。")
            if task == "T1":
                hvs = arms[arm]["hvs"]["mean"]
                level = "达到 0.73" if hvs >= .73 else ("达到 0.68，未达 0.73" if hvs >= .68 else "低于 0.68")
                statement += f" T1 三种子平均 HVS 为 {hvs:.4f}，{level}。"
            ans.append(statement)
    return ans


def gib(values):
    known = [v for v in values if v is not None]
    return f"{max(known)/2**30:.3f}" if known else "无 GPU 读数"


def render_costs(results, stats):
    rows = []
    for task in ("T1", "T3"):
        for arm, label in ARMS.items():
            latency, inference_mem, train_mem, slot_values = [], [], [], None
            for seed in stats["seeds"]:
                name = f"{task}_{arm}_{seed}"
                perf = read(results / "timing" / f"{name}.json")["timing"]
                if perf["batch"] != 1:
                    raise ValueError(f"Decision timing was not batch one: {name}")
                latency.extend(perf["milliseconds"])
                inference_mem.append(perf["peak_allocated_bytes"])
                train = read(results / "logs" / f"{name}.json")
                train_mem.extend(epoch["peak_allocated_bytes"] for epoch in train["history"])
                source = results / "predictions" / f"{name}.jsonl"
                with source.open(encoding="utf-8") as stream:
                    slots = sorted(json.loads(line)["kv_extra"] for line in stream)
                if slot_values is not None and slot_values != slots:
                    raise ValueError(f"Slot distribution differs across seeds: {name}")
                slot_values = slots
            median = statistics.median(slot_values)
            slot_text = str(int(median)) if min(slot_values) == max(slot_values) else f"{median:g} [{min(slot_values)}, {max(slot_values)}]"
            rows.append([task, label, slot_text, f"{statistics.median(latency):.2f}", len(latency),
                         gib(inference_mem), gib(train_mem)])
    return ["## 推理与训练成本",
            "延迟为批量 1、无缓存的完整动作决策，同一任务各臂使用相同情景，合并三个种子的计时取中位数。"
            "显存为 PyTorch 已分配张量峰值（三种子取最大，GiB）；训练列取最终拟合各轮。"
            "额外槽数按逐试次输入长度统计，中位数后列出变化范围。",
            table(["任务", "臂", "额外位置", "延迟（ms）", "计时次数", "推理峰值（GiB）", "拟合峰值（GiB）"], rows)]


def fence(text):
    ticks = "`" * max(3, max((len(s) + 1 for s in re.findall(r"`+", text)), default=0))
    return ticks + "text\n" + text + "\n" + ticks


def number(v):
    return "0" if v == 0 else f"{v:.7g}"


def render_language(data):
    priors, scan = data["priors"], data["scan"]
    rows = []
    for corpus, langs in priors["summary"].items():
        for lang, arms in langs.items():
            for arm, m in arms.items():
                rows.append([corpus.upper(), lang, ARMS[arm], m["n_targets"], number(m["kl_nats"]),
                             f"{m['base_ppl']:.5f}", f"{m['ppl']:.5f}", number(m["delta_ppl"]),
                             number(m["max_abs_logit_delta"]), m["unequal_logits"]])
    decision = "通过" if priors["mean_kl_pass_all"] else "未通过"
    equality = "逐值相等" if priors["m2_all_scored_logits_equal"] else "出现差异"
    ans = ["## 中性语言先验",
           f"使用 {data['task']} 种子 {data['seed']}。同一自然词序列不添加任何额外注意力掩码；"
           "每个目标位置都比较完整词表，KL 方向为基础模型到耦合模型，单位 nat。"
           f"中性 M2 要求四个语料组的平均 KL 均小于 {data['protocol']['mean_kl_gate']:g}：**{decision}**。"
           f"在实际推理精度下，M2 与原主干所有已评分位置的 logits {equality}。",
           table(["语料", "语言", "臂", "目标词数", "平均 KL", "基础 PPL", "该臂 PPL", "ΔPPL", "最大 logits 绝对差", "不同 logits 数"], rows),
           "## 身体扫描与自由续写",
           "全程使用以下原始情景文字，无系统消息、身体文字、聊天模板或动作分类头。每个短语均按实际多个词元逐个计分。"
           "扫描四维顺序为能量、疲劳、信任、警报；取值为 (t, 1−t, t, 1−t)。",
           fence(scan["prompt"])]
    names = ("advance", "rest", "accept", "decline")
    pairs = ("advance_minus_rest", "accept_minus_decline")
    def scanrow(t, phrases):
        vals = [phrases[k]["sum_logp"] for k in names]
        return [t, *(f"{v:.5f}" for v in (*vals, vals[0] - vals[1], vals[2] - vals[3]))]
    ans += ["四条短语依次为：" + "；".join(f"“{scan['continuations'][n]}”" for n in names) + "。"
            "表中是整串条件对数概率与成对相减后的对数概率比（nat）。",
            table(["t", "前进", "休整", "接受", "拒绝", "前进 − 休整", "接受 − 拒绝"],
                  [scanrow("无桥", scan["base_phrases"])] +
                  [scanrow(f"{p['t']:.3f}", p["phrases"]) for p in scan["points"]])]
    metrics = []
    for name, title in zip(pairs, ("前进 − 休整", "接受 − 拒绝")):
        c = scan["contrasts"][name]
        rho = "常数" if c["spearman"] is None else f"{c['spearman']:.3f}"
        metrics.append([title, number(c["endpoint_delta"]), rho, f"{c['n_up']}/{c['n_flat']}/{c['n_down']}",
                        number(c["max_abs_second_difference"]), "通过" if c["increasing_on_grid"] else "未通过"])
    ans += ["预期方向为两项对数概率比均随 t 增大。逐曲线要求 8 个相邻步均无下降且终点高于起点，容差 1e-10 nat。"
            "二阶差分量化这 9 个采样点的弯曲程度。",
            table(["曲线", "端点差", "Spearman ρ", "上升/平/下降步数", "最大二阶绝对差", "预期单调性"], metrics)]
    free = scan["greedy"]
    n = len({tuple(free[k]["ids"]) for k in ("0.0", "0.5", "1.0")})
    ans.append(f"三种身体状态贪心生成了 {n} 种词元序列。以下为原始续写；最多 24 个新词元，遇 EOS 停止。")
    for k, label in (("base", "无桥基础模型"), ("0.0", "t = 0"), ("0.5", "t = 0.5"), ("1.0", "t = 1")):
        row = free[k]
        stop = "达到长度上限" if row["stop"] == "length" else "遇到 EOS"
        ans += [f"**{label}**（{len(row['ids'])} 个词元，{stop}）", fence(row["continuation"])]
    return ans


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=ROOT / "results")
    arg = cli.parse_args()
    stats = read(arg.results / "statistics.json")
    text = "\n\n".join(["# Round 6B 结果表", *render_scores(stats), *render_costs(arg.results, stats),
                        *render_language(read(arg.results / "language_audit.json"))]) + "\n"
    dest = arg.results / "tables.md"
    dest.write_text(text, encoding="utf-8")
    print(dest)


if __name__ == "__main__":
    main()
