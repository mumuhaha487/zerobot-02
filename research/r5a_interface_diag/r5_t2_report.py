"""Chinese T2 report section, generated from locked trial-level results."""
from pathlib import Path

from t2 import PRIMARY, read


NAMES = {
    "r4_mlp": "① 裸原题，48 宽 MLP",
    "raw_ridge": "② 裸原题，PCA 岭回归",
    "raw_yesno": "③ 裸问，Yes/No 双差",
    "native_zero": "④ 原生问答，0 token",
    "native_short96": "⑤ 原生问答，最多 96 token",
    "raw_batched": "对照：裸问，同批处理",
    "query_hidden_ridge": "对照：裸问，隐态差＋岭回归",
}
FAMILIES = ("negation", "contrast", "agent_patient", "utility_swap")
CONTRASTS = (
    ("raw_ridge_minus_r4_mlp", "正则探针 − 原 MLP（同一裸原题隐态）"),
    ("query_hidden_ridge_minus_raw_ridge", "问句隐态差 − 原题隐态（同类探针）"),
    ("raw_yesno_minus_query_hidden_ridge", "Yes/No 双差 − 隐态差探针（同一裸问）"),
    ("raw_batched_minus_raw_yesno", "批量裸问 − 单句裸问（同一文本、评分）"),
    ("native_zero_minus_raw_batched", "原生 0 − 批量裸问（相同组队与评分）"),
    ("native_short96_minus_native_zero", "原生 96 − 原生 0（相同问法、评分）"),
)


def pct(x):
    return f"{x * 100:.1f}%"


def effect(v):
    low, high = v["ci95"]
    return f"{v['delta'] * 100:+.1f} [{low * 100:+.1f}, {high * 100:+.1f}]"


def section(out):
    out = Path(out)
    data = {m: read(out / m / "t2.json") for m in ("2b", "4b") if (out / m / "t2.json").is_file()}
    if not data:
        raise ValueError("No T2 results available")
    lines = ["## T2：换接口能读懂句法反转吗？", "",
             "留出集有 64 对句子。每对用相同的词，正确动作却相反；两句都答对才得 1 对。"
             "下表 BA 是逐句平衡准确率，最后四列是每族答对的整对数，各满分 16。", "",
             "| 模型 | 接口与读出 | BA | 整对 /64 | 否定 | 转折 | 施受关系 | 得失互换 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for m, o in data.items():
        for arm in PRIMARY + ["raw_batched", "query_hidden_ridge"]:
            s = o["summary"][arm]
            f = " | ".join(str(s["families"][k]["pair_exact"]) for k in FAMILIES)
            lines.append(f"| {m.upper()} | {NAMES[arm]} | {pct(s['ba'])} | {s['pair_exact']} | {f} |")
    lines += ["", "③④⑤用同一对正反问，分别问接受和拒绝哪一个对自己的群体更有利。"
              "主分数是接受问的 Yes−No 减拒绝问的 Yes−No，大于零才接受。"
              "③与①同时改变了问法和读出；额外的隐态差探针固定③的两个问句，比较词表打分与训练读出。", "",
              "**训练成绩能解释多少？** 192 条训练句属于 96 个世界、8 种模板。"
              "训练中每折整种模板连同所属世界一起留出；只在剩余模板上估计标准化、PCA 和回归。"
              "按折外整对数、再按 BA 选择秩与惩罚强度。", "",
              "| 模型 | 读出 | 训练整对 /96 | 折外整对 /96 | 最终秩 / λ | 留出整对 /64 |",
              "|---|---|---:|---:|---:|---:|"]
    for m, o in data.items():
        for a, desc in (("r4_mlp", "原 MLP"), ("raw_ridge", "原题隐态探针"), ("query_hidden_ridge", "问句隐态差探针")):
            cv = o["cv"].get(a, {}).get("selected")
            rank = f"{cv['rank']} / {cv['lambda']:g}" if cv else "固定宽 48"
            oof = cv["oof"]["pair_exact"] if cv else "未做选参"
            lines.append(f"| {m.upper()} | {desc} | {o['train'][a]['pair_exact']} | {oof} | {rank} | "
                         f"{o['summary'][a]['pair_exact']} |")
    rec = []
    for m, o in data.items():
        s, new = o["summary"], o["mlp_replay"]
        rec.append(f"{m.upper()} 有 {new['trainable_parameters']:,} 个头参数，换强正则后留出"
                   f"由 {s['r4_mlp']['pair_exact']}/64 变为 {s['raw_ridge']['pair_exact']}/64")
    lines += ["", "；".join(rec) + "。训练满分和留出低分显示原头对训练世界拟合过强；"
              "正则化能补回的部分，应以同一隐态上的配对差值衡量。", "",
              "**同一批题上的增益。** 下列是后者为基准的整对率差，单位为百分点；"
              "方括号是按世界配对重采样 10,000 次的逐项 95% 区间。", "",
              "| 比较 | " + " | ".join(m.upper() for m in data) + " |",
              "|---|" + "---:|" * len(data)]
    for key, label in CONTRASTS:
        lines.append("| " + label + " | " + " | ".join(effect(o["paired"][key]["pair_rate"])
                                                         for o in data.values()) + " |")
    lines.append("")
    for m, o in data.items():
        batch = o["physical_batch_check"]["action_mismatches"]
        z = o["summary"]["native_zero"]["families"]
        t = o["summary"]["native_short96"]["families"]
        short = o["short_tokens"]
        lines.append(f"- {m.upper()}：单句改成批量裸问，{batch}/128 个动作改变。原生 0→96 时，"
                     f"否定 {z['negation']['pair_exact']}→{t['negation']['pair_exact']}/16，"
                     f"转折 {z['contrast']['pair_exact']}→{t['contrast']['pair_exact']}/16。"
                     f"256 个方向平均用 {short['mean']:.1f} token，{short['at_cap']} 个达到上限，"
                     f"{short['ended_naturally']} 个产生自然结束标记。")
    spell = []
    for m, o in data.items():
        ss = o["token_spelling_sensitivity"]
        vals = "、".join(str(ss[k]["pair_exact"]) for k in ("raw_yesno", "native_zero", "native_short96"))
        spell.append(f"{m.upper()} 为 {vals}")
    lines += ["", "主读数沿用 R4B 的带前导空格词元 ` Yes`、` No`。"
              "换成无前导空格的 `Yes`、`No`，③④⑤的整对数：" + "；".join(spell) + "（满分 64）。"]
    if set(data) == {"2b", "4b"}:
        from scale_check import Panel, align, comparison
        from t2 import rows
        locked = rows()["test"]
        panel = Panel(locked)
        aligned = {m: align(locked, o["rows"]) for m, o in data.items()}
        xs = []
        for k, label in (("native_zero", "原生 0"), ("native_short96", "原生 96")):
            by_m = {m: panel.action_metrics([r["arms"][k]["action"] for r in rs]) for m, rs in aligned.items()}
            v = comparison(by_m)["pair_rate"]["delta_4b_minus_2b"]
            xs.append(label + " 为 " + effect({"delta": v["mean"], "ci95": [v["lo"], v["hi"]]}))
        lines += ["", "**同接口比较 4B − 2B。** 整对率差（百分点及 95% 区间）：" + "；".join(xs) + "。"]
    return "\n".join(lines) + "\n"
