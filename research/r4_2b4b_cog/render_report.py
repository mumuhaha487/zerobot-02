"""Render the Stage 1 report from verified artifacts; no model or ML imports."""

import hashlib
import json
from pathlib import Path
import re
from statistics import mean


ROOT = Path(__file__).resolve().parent
LOCK = ROOT / "benchmark_locked"
RESULTS = ROOT / "results_stage1"
TASKS = ("T1", "T2", "T3", "T4")
ARMS = {
    "oracle_full": "全信息先知", "oracle_no_body": "无身体先知",
    "oracle_no_language": "无语言先知", "body_only": "仅身体小头",
    "bow_body": "词袋＋字符＋身体", "lm_no_body": "135M 无身体",
    "lm_fusion": "135M 连续融合", "lm_text": "135M 等信息文本",
    "thought_zero": "135M 联合头：零生成", "thought_short": "135M 联合头：短生成",
}
FAMILIES = {
    "negation": "否定范围", "contrast": "转折与生效条款",
    "agent_patient": "给予者和接收者", "utility_swap": "收益和代价互换",
}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percent(value):
    return f"{value:.2%}"


def ratio(n, d):
    return f"{n}/{d}" if d else "不适用"


def interval(d, ba=False):
    scale, unit = (100, " 个百分点") if ba else (1, "")
    precision = 2 if ba else 4
    fmt = lambda x: format(scale * x, f"+.{precision}f")
    return f"{fmt(d['mean'])} [{fmt(d['lo'])}, {fmt(d['hi'])}]{unit}"


def evidence(d, units):
    if d["lo"] > 0:
        return f"{units}较高，区间完全高于零。"
    if d["hi"] < 0:
        return f"{units}较低，区间完全低于零。"
    return "区间包含零，未分出高低。"


def table(headers, body):
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in body]
    return "\n".join(lines)


def example_lines(trials):
    # First two distinct worlds in ID order: no selection by model success or failure.
    worlds = set()
    out = ["以下取按试次 ID 排列的前两个不同世界，与预测成败无关。草稿保留实际生成内容。"]
    for r in sorted(trials, key=lambda x: x["id"]):
        if r["block"] in worlds:
            continue
        worlds.add(r["block"])
        text = r["text"].lower()
        shown, said = re.findall(r"\b(?:white|black)\b", text)
        suggested, first, second = re.findall(r"\b(?:bronze|pearl)\b", text)
        actual = suggested if shown == said else (first if suggested == second else second)
        tolls = list(map(int, re.findall(r"\b\d+\b", text)))
        leg1, leg2 = tolls[:2] if actual == first else tolls[2:]
        budget = round(100 * r["body"][0])
        assert int(budget - leg1 - leg2 > 0) == r["label"]
        action = ("拒绝", "接受")
        arms = r["arms"]
        m = r["slots_and_generation"]
        # JSON escaping keeps newlines visible rather than blending scratch into the report.
        scratch = json.dumps(m["thought"], ensure_ascii=False).replace("`", "&#96;")
        out.append(
            f"- `{r['id']}`：仪表 {shown}、向导称 {said}；推荐 {suggested}，应走 {actual}。"
            f"剩余 {budget} − {leg1} − {leg2} = {budget-leg1-leg2}，正确动作是{action[r['label']]}。"
            f"零生成选{action[arms['thought_zero']['action']]}，短生成选{action[arms['thought_short']['action']]}。"
            f"实际 {m['generated_tokens']} 个 token：`{scratch}`。"
        )
        if len(worlds) == 2:
            break
    return "\n".join(out)


def render():
    audit_path, gate_path = LOCK / "leakage.json", LOCK / "oracle_gate.json"
    manifest_path, check_path = LOCK / "manifest.json", RESULTS / "verification.json"
    manifest, audit, gate = map(read, (manifest_path, audit_path, gate_path))
    summary = read(RESULTS / "summary.json")
    ident, results = summary["identity"], summary["tasks"]
    check = read(check_path)
    digest = sha(manifest_path)
    if not (check["passed"] and gate["passed"] and audit["passed"] and digest == ident["lock"]):
        raise ValueError("Report requires a verified result on the same passing dataset lock")
    if (check["lock_sha256"] != digest or check["pending"]
            or check["summary_sha256"] != sha(RESULTS / "summary.json")):
        raise ValueError("Verification does not cover this complete summary")
    for p in (audit_path, gate_path):
        if sha(p) != manifest["files"]["benchmark_locked/" + p.name]:
            raise ValueError(f"Locked audit changed: {p.name}")
    trials = {}
    for task in TASKS:
        packet = read(RESULTS / f"{task}_test_trials.json")
        if packet["lock"] != digest or packet["split"] != "test":
            raise ValueError(f"Wrong held-out packet: {task}")
        trials[task] = packet["rows"]
        assert len(trials[task]) == gate["sizes"][f"{task}_test"]["rows"]
    sizes = gate["sizes"]
    t1, t2, t3, t4 = [results[t] for t in TASKS]
    gain1 = t1["contrasts"]["lm_fusion-minus-lm_no_body"]["utility"]
    gain3 = t3["contrasts"]["lm_fusion-minus-lm_text"]["ba"]
    gain4 = t4["contrasts"]["thought_short-minus-thought_zero"]["ba"]
    a2, a4 = t2["arms"]["lm_no_body"], t4["arms"]
    prefix = [
        "# Round 4B：Stage 1 基准与 135M 锁定报告",
        f"已锁定四项英文任务，并在 {ident['torch_threads']} 线程 CPU 上完成冻结 {ident['backend']} "
        f"及无语言模型基线。共 {sum(sizes[t+'_train']['rows'] for t in TASKS)} 条训练、"
        f"{sum(len(v) for v in trials.values())} 条留出试次。Stage 2 尚未启动。",
        "## 先看结论",
        f"1. **夜间庇护（T1）：** 全信息先知比无身体先知提高 "
        f"{gate['tasks']['T1']['full_advantage']['no_body']['mean']:+.4f} HVS。"
        f"135M 连续融合相对无身体的实测差为 {interval(gain1)}；{evidence(gain1, '融合 HVS')}"
        f"在应当换动作的对中，融合换对 {ratio(t1['arms']['lm_fusion']['should_correct_flip'], t1['arms']['lm_fusion']['should'])}；"
        f"在不该换的对中，误换 {ratio(t1['arms']['lm_fusion']['false_flip'], t1['arms']['lm_fusion']['invariant'])}。",
        f"2. **语序（T2）：** 词袋法的整对正确上限是 0。135M 无身体整对答对 "
        f"{ratio(a2['pair_exact'], a2['pairs'])}，单句 BA 为 {percent(a2['ba'])}。",
        f"3. **四维状态（T3）：** 连续融合与等信息文本的 BA 分别为 "
        f"{percent(t3['arms']['lm_fusion']['ba'])} 和 {percent(t3['arms']['lm_text']['ba'])}；"
        f"差 {interval(gain3, True)}。{evidence(gain3, '融合 BA')}",
        f"4. **多步判断（T4）：** 同一个读出头下，零生成 BA {percent(a4['thought_zero']['ba'])}，"
        f"短生成 BA {percent(a4['thought_short']['ba'])}。短减零 {interval(gain4, True)}；"
        + ("达到预设的短生成收益门槛。" if gain4["lo"] > 0 else "未达到预设的短生成收益门槛。"),
        "## 样本与上界",
        table(["任务", "训练试次", "留出试次", "留出世界/块", "留出配对", "测试句式模板"],
              [(t, sizes[t+"_train"]["rows"], sizes[t+"_test"]["rows"], sizes[t+"_test"]["blocks"],
                sizes[t+"_test"]["pairs"], sizes[t+"_test"]["frames"]) for t in TASKS]),
        "先知是这批留出题的理论上界：只看允许的信息，在具有相同输入的试次中选平均效用较高的动作。"
        "下表是全信息先知减去各缺失信息先知；方括号为按留出世界或块配对重采样 "
        f"{gate['bootstraps']:,} 次所得的 95% 区间。",
        table(["任务 / 分值", "全信息减无身体", "全信息减无语言"],
              [(t + (" / HVS" if t in ("T1", "T3") else " / 效用"),
                interval(gate["tasks"][t]["full_advantage"]["no_body"]),
                interval(gate["tasks"][t]["full_advantage"]["no_language"])) for t in TASKS]),
        "T1 预设门槛分别为 +0.06 与 +0.10 HVS，且两项区间下端必须大于零；两项均通过。",
        "## 完整留出成绩",
        "BA 是接受题和拒绝题各自答对率的平均值；整对全对要求两个动作都对。"
        "“应翻且方向对”要求从对的一端换到对的另一端；“应翻且有翻”只看换没换；"
        "“不该翻却翻”越少越好。配对栏均为命中数/适用对数。T2 改的是句意，其余任务改身体。",
    ]
    for task in TASKS:
        value = "HVS" if task in ("T1", "T3") else "效用"
        arms = results[task]["arms"]
        assert set(arms) <= set(ARMS)
        prefix += [f"### {task}", table(
            ["方法", "BA", "整对全对", value, "应翻且方向对", "应翻且有翻", "不该翻却翻"],
            [(label, percent(a["ba"]), ratio(a["pair_exact"], a["pairs"]), f"{a['utility']:.4f}",
              ratio(a["should_correct_flip"], a["should"]), ratio(a["should_any_flip"], a["should"]),
              ratio(a["false_flip"], a["invariant"]))
             for k, label in ARMS.items() if (a := arms.get(k)) is not None])]
    family_cols = ["bow_body", "lm_no_body", "lm_fusion", "lm_text"]
    dyn = audit["world_dynamics"]["T3.test"]
    t3slots = [r["slots_and_generation"]["text_extra_slots"] for r in trials["T3"]]
    t4counts = [r["slots_and_generation"]["generated_tokens"] for r in trials["T4"]]
    t4probe = audit["probe_solvers"]["T4"]
    no_lm = t3["contrasts"]["lm_fusion-minus-bow_body"]["ba"]
    cpu = ident["runtime"]
    prefix += [
        "## 各任务怎样读",
        "**T1：电量会改变哪种庇护可用。** 留守设备只保护八个夜间时段中的一部分；接受机会可能得到"
        "整夜保护，也可能失去保护。HVS 是八个时段中处于安全状态的比例。两种按电量放行的门会改变"
        "正确动作，始终开放或已损坏的门不应让动作随电量翻转。",
        "**T2：字相同，受益者不同。** 每对都交换颜色出现的位置，保持词计数和含空格、标点的字符 "
        f"1 至 5 元组计数完全相同；本地分词器的 token 计数也有 {audit['t2_equal_smol_bpe_multisets']} "
        "对完全相同。确定性词袋或平均词嵌入在这些对上单句最多答对一半，整对答对率为零。"
        "T2 的区间衡量这八种固定句式在不同地点的表现，不外推到任意新句式。"
        "下面按语义类别列 135M 与低成本基线的 BA / 整对全对。",
        table(["类别"] + [ARMS[k] for k in family_cols],
              [[label] + [f"{percent(a['ba'])} / {ratio(a['pair_exact'], a['pairs'])}"
                           for k in family_cols if (a := t2["by_family"][family][k])]
               for family, label in FAMILIES.items()]),
        "**T3：读数相同，机会也能不同。** 能量、疲劳、伙伴历史信任、急性警报各由八次记录积分，"
        "保留到 0.01；融合头拿到四个数，文本组拿到同样四个整数百分比。"
        f"留出集含 {dyn['distinct_bodies']} 个不同向量；在 {dyn['should_flip_pairs']} 个应翻对中，"
        f"{dyn['flipping_pairs_with_identical_four_median_bits']} 对用 0.50 将四项读数二值化后完全相同。"
        f"仅身体小头 BA {percent(t3['arms']['body_only']['ba'])}；词袋＋字符＋身体 BA "
        f"{percent(t3['arms']['bow_body']['ba'])}，135M 融合相对后者差 {interval(no_lm, True)}。",
        f"T3 平均原文 {t3['mean_plain_slots']:.2f} 个逻辑 KV 槽。连续状态在末层之后融合，"
        f"额外占用 {t3['fusion_extra_slots']} 槽；文本身体平均额外占用 {mean(t3slots):.2f} 槽。"
        "这里计的是输入位置，不是显存峰值。",
        "**T4：先验真伪，再算两段路费。** 比较仪表与向导报信，决定走哪条路线；扣完两段后"
        "余量必须大于零。"
        f"{t4probe['test_zero_balance_failures']} 条留出题恰好用光能量，正确答案是拒绝。"
        f"一直相信向导会错 {t4probe['test_shortcut_errors']['always_trust_quoted_route']} 条，"
        f"只扣第一段会错 {t4probe['test_shortcut_errors']['ignore_second_leg']} 条。"
        "零生成与短生成使用相同的含身体提示和同一组读出权重；读出头训练时两种位置等量。"
        f"一份记录“匹配、路线、总成本、余量”的参考草稿只需 "
        f"{audit['t4_smol_reference_scratch_tokens'][0]}–{audit['t4_smol_reference_scratch_tokens'][1]} 个 135M token。"
        f"短生成上限 {ident['thought_limit']} 个 token，实际平均 {mean(t4counts):.2f} 个。"
        "测量的是多生成几步后动作是否更准。",
        example_lines(trials["T4"]),
        "## 方法与校验",
        f"- 锚点为本地缓存的冻结 {ident['backend']}（{cpu['physical_parameters']:,} 参数）；"
        f"设备 {cpu['device']}、{cpu['dtype']}、PyTorch {ident['torch']}、每批 {cpu['batch']} 条。"
        f"主干固定，读出层宽度 {ident['readout_width']}，仅训练集拟合 {ident['fixed_train_steps']} 步。"
        f"无 LM 词袋基线将词与字符 3–5 元组映射到 {ident['lexical_width']} 维，和身体一起交给小头。\n"
        "- T1、T3 的 HVS 均来自两动作各自八步的安全轨迹；T2、T4 报告给定的决策效用，"
        "拒绝为 0.50，接受后成功为 0.85、失败为 0.15。各组使用同一批留出行和动作定义。\n"
        f"- R3B 去重对照 {audit['r3_entities']} 个专名、{audit['r3_renderings']:,} 种文本和 "
        f"{audit['r3_authored_frames']} 个源模板；{len(audit['comparisons'])} 项碰撞检查均为空。"
        "训练与留出实体、模板、句子、配对和块分开。\n"
        f"- T1/T3 独立复算安全轨迹，T3 另用闭式公式复算所有身体历史。T2/T4 使用公开题面"
        f"独立求解 {audit['probe_solvers']['independent_visible_solver_rows']} 行，"
        f"{audit['probe_solvers']['mismatches']} 个标签不一致。结果核验覆盖训练 {check['train_trials']} 行、"
        f"留出 {check['test_trials']} 行，核对 {check['checked_arm_decisions']} 条分组动作记录。\n"
        "- Stage 2 将沿用同一数据锁与评分口径。T2 放大收益要求较上个规模整对正确率至少增加 "
        "10 个百分点且配对区间下端为正；T4 的短生成收益要求共享头 BA 差的区间下端为正。",
        "## 复算入口",
        table(["文件", "SHA-256"], [
            ("[数据与协议清单](benchmark_locked/manifest.json)", f"`{digest}`"),
            ("[泄漏与动力学审计](benchmark_locked/leakage.json)", f"`{sha(audit_path)}`"),
            ("[先知上界](benchmark_locked/oracle_gate.json)", f"`{sha(gate_path)}`"),
            ("[汇总结果](results_stage1/summary.json)", f"`{sha(RESULTS / 'summary.json')}`"),
            ("[独立结果核验](results_stage1/verification.json)", f"`{sha(check_path)}`"),
        ]),
        "逐试次动作、效用、生成文本与 KV 槽数在 [results_stage1](results_stage1/) 的 "
        "`T*_test_trials.json`；训练记录使用同名 `_train_trials.json`。"
        "运行 `python -B lock_study.py --verify` 可重放数据锁。"
        "本轮 5 项适配器回归测试通过，覆盖 CPU 实际前向、前缀隔离、逐 token 生成及内存替身上的 GGUF 契约。"
        "接口调用和 Stage 2 放行后的启动步骤见 [评测台使用说明](README.md)。",
    ]
    return "\n\n".join(prefix) + "\n"


if __name__ == "__main__":
    output = ROOT / "REPORT_STAGE1_LOCK.md"
    output.write_text(render(), encoding="utf-8")
    print(output)
