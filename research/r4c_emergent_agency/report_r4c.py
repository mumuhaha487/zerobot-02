"""Render conclusions from the held-out data, keeping all failed controls visible."""

import numpy as np


def overview(ex, st):
    def avg(e, path):
        def get(x):
            for k in path:
                x = x[k]
            return x
        return np.mean([get(b) for b in ex[e]["blocks"]])
    e1, e2, e3, e4 = (st[k] for k in ("E1","E2","E3","E4"))
    def yes(s, *keys):
        return all(s[k]["mean"] > 0 and s[k]["q"] < .05 for k in keys)
    modes = int(32 * avg("E1", ("arms","full","separated")))
    r = avg("E1",("arms","full","retain"))
    h, f = (avg("E3",(c,"full","first_p")) for c in ("hidden","free"))
    p = lambda ph, arm, k: avg("E2", ("phases",ph,arm,k))
    rec = e2["e2_equal"]
    trauma = ("匹配经历后仍显著变慢" if yes(e2,"e2_equal") else "匹配经历后没有显著变慢")
    protocol = yes(e4,"e4_base_mi","e4_base_shuffle","e4_base_chronic")
    protocol_long = yes(e4,"e4_long_mi","e4_long_shuffle","e4_long_chronic")
    return [
        "| 猜想 | 直接观察 | 裁决 |", "|---|---|---|",
        f"| E1 同环境分化 | {modes}/32 个世界检出分离流派；24 h 保留 {r:.1%}。 | "
        + ("支持可移植的路线偏好" if modes >= 24 and yes(e1,"retention","surgery","shape_noise") else "部分支持，需分别看分支与对照")
        + "。去掉慢权反馈后流派消失；饥饿增益改为常数后仍有分化。 |",
        f"| E2 反直觉反转 | 初期末段拒绝有害甜信号 {p('A','dual','reject_tail'):.1%}，对有用刺耳信号关注且避险 {p('A','dual','joint_tail'):.1%}。 | "
        + ("支持按延迟后果改选" if yes(e2,"e2_reject","e2_respond","e2_time_mf") else "初次和换位后表现须分别判断")
        + f"；同一对象重建信任在{trauma}（旧减新 {rec['mean']:+.1f} 轮）。 |",
        f"| E3 自费试探 | 首步试探 {h:.1%} → {f:.1%}；隐藏 HVS 比无模型身体高 {e3['mf']['mean']*100:.1f} 个百分点。 | "
        + ("达到信息去价值化和两类生存对照门槛" if yes(e3,"drop","ban","mf","sham") else "部分支持，分看行为和生存")
        + "；是为选择后续动作而买信息。 |",
        f"| E4 无脚本通信 | 原版互惠中，正常减打乱 HVS {e4['e4_base_shuffle']['mean']:+.3f}；正常减自小禁发 {e4['e4_base_chronic']['mean']:+.3f}。 | "
        + ("原版和长迹版均支持有生存功能的局部约定。" if protocol and protocol_long else
           "原版支持有生存功能的局部约定。" if protocol else "仅长迹版通过功能和自小禁发对照。" if protocol_long else
           "未同时打通解码、乱序和慢性禁发三项对照。") + "竞争下未检出更多沉默或更大分工。 |",
    ]


def build(ex, stats, modules):
    parts = ["# Round 4C｜数字生命能否凭自己的经历改变看法？", "",
        "这里把“看法”变成可检验的动作：面对同一条路是否持久地选不同方向，甜的对象伤害自己后是否还接近，已有免费答案时是否还花钱询问，收到搭档的消息后是否真的更能生存。独立样本是世界或双体对，而不是某个动作。",
        "", "## 总控结论", "", *overview(ex,stats), "",
        "## 口径与复跑", "",
        "每项 32 个独立留出块，共 128 个；种子、对照与判据见 [实验约定](PROTOCOL.md)。沿用 [R3 双系统与 HVS 口径](../astra_sim_lab/round3/protocol.md)；本轮是四个任务专用的轻量机制实现，不是同一个训练权重跨四项使用。主实验为连续率；E3 另抽检脉冲运动读出。所有适应信号来自环境的能量收入、消耗或损伤。没有文本提示、人设、符号词典或额外探索／社交奖励。",
        "", "HVS 是固定观察窗里「活着且能量 ≥0.32」的时步比例。E2 跟踪保留慢记忆的谱系，死亡后有新一代；E3 同一张评估图内死亡吸收；E4 按双方各自全部时步计分。因边界、收益与死亡规则不同，不跨生态比较 HVS 的绝对值。",
        "", "在本目录运行 `python run_r4c.py`；依赖 Python 3 和 NumPy。入口先固定 BLAS／OpenMP 为单线程，在 Windows／Linux 再固定一个逻辑 CPU，不探测 GPU。E1 只在父进程等待时启动匿名冷启子进程。运行 `python verify_two.py` 会执行两次完整试验，重读全部源文件指纹与生成文件，逐字节比较并写出 [核验回执](REPRODUCED.json)。各版本 Python／NumPy 和 SHA-256 见 [清单](MANIFEST.json)。", ""]
    titles = ("同世界的路线分化","延迟后果与信任翻转","信息去价值化","互惠与零和竞争")
    for (name,data), module, title in zip(ex.items(),modules,titles):
        section = module.report(data,stats[name])
        first, _, rest = section.partition("\n")
        if first.startswith("#"):
            section = rest.lstrip()
        parts += [f"## {name}｜{title}", "", f"![{title}](figures/{name.lower()}.svg)", "", section, ""]
        if name == "E1":
            collapsed = [b["arms"]["full"] for b in data["blocks"] if b["arms"]["full"]["negative"] == 16]
            opening = [sum(b["first_risk"]) for b in collapsed]
            if opening:
                parts += [f"**失败块回看。** 冷启动后 16 人全属稳健派的 {len(opening)} 个世界里，第一次收获仍有 {min(opening)} 至 {max(opening)} 人选择风险路。这里观察到了早期行为差异，却没能在共同环境中保住它。等方差噪声自身也能有较高保留率，所以真正有区分力的是块内出现两个群，加上慢权交换后的立即换边。这里的两条道路和竞争回路是预设的，不同个体没有耗用彼此的资源。", ""]
        if name == "E4":
            pairs = [tuple(np.argmax(v, axis=1).tolist()) for b in data["blocks"] for v in b["base"]["A"]["panel"]["send_p"]]
            parts += [f"**它们用了同一本词典吗？** 描述性回看原版互惠组：把每个发端在两种私有读数下最常用的两个输出按顺序记录（0 为沉默，1–4 为无词义符号），{len(pairs)} 个发端共出现 {len(set(pairs))} 种组合。首个预定双体的两端分别是 {pairs[0]} 和 {pairs[1]}。同样能帮助对方作选择，所用符号却不必相同。", ""]
        parts += [f"[该实验的逐块读数及差值](results/{name.lower()}.json)", ""]
    m = sum(len(v) for v in stats.values())
    parts += ["## 统计复核", "",
        f"共 {m} 项计划比较，合为一个 Holm 族。均值差和 95% 区间以独立世界为单位配对重采样 10,000 次。精确双侧符号检验按非零块的正负数计算二项尾概率；绝对差 ≤10⁻¹² 作并列。区间估计均值，p 值检验方向；不能用某一对照的不显著来证明等效。比例差以 0–1 表示，0.10 即 10 个百分点。所有块包括未达标、无可配对移植者及删失者，具体记法见各节。", "",
        "| 实验及差值方向 | 块均差 [95% CI] | 正/负/平 | 精确 p | Holm q |", "|---|---:|---:|---:|---:|"]
    for name, group in stats.items():
        for v in group.values():
            parts.append(f"| {name} {v['label']} | {v['mean']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] | {v['pos']}/{v['neg']}/{v['ties']} | {v['p']:.3g} | {v['q']:.3g} |")
    parts += ["", "## 给 2B/4B 轨道的接口", "",
        "1. **先接 E3。** 冻结语言模型，只让它把当前感觉变为匿名读数。身体保存慢权，独立的小表保存「读数、动作、下一读数、实测能量」。由统一执行器比较一步和两步的后果；不把任何“该探索了”写进提示词。用首步试探下降、假线索和禁试探 HVS 三项验收。",
        "2. **再接 E1/E2。** 把可移植身体、在线后果模型与冻结模型缓存分开序列化。保留真实供体/假手术、匿名端口、无提示效用换位、同经历重放；这样才能判断偏好来自学过的身体、预测模型，还是输入词的语义。",
        "3. **最后接 E4。** 给两体各自的观察、账本和随机流，广播只传整数且收费；不要让对方读隐藏向量或共享生成缓存。先测正常/同边际乱序/自小禁发，再看消息互信息和接收者是否改选。把“能读出线索”与“交流能让双方活得更好”设为两个验收项。",
        "", "这些结果检验的是可迁移的选择机制。是否能在冻结 2B/4B 的真实感觉噪声、延迟与上下文里保留效应，要由同样的冻结对照给出答案。"]
    return "\n".join(parts)
