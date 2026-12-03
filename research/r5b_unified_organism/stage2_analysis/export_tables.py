"""Render the Chinese statistical appendix using audited, paired primary and supplement results."""

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path

import stats as s


LABEL = {"oracle_dual":"Oracle 双系统", "bow_dual":"BoW 双系统", "static":"静态体",
         "oracle_mf":"Oracle 无模型体", "2b":"2B 双系统", "4b":"4B 双系统"}
for model in s.MODELS:
    for mode,cn in zip(s.MODES,("双系统","无模型体","无身体 LM"),strict=True):
        LABEL[f"{model}/{mode}"] = model.upper()+" "+cn

DISPLAY = (
    ("probe_drop","U1 问率降幅","百分点","每块隐藏首问策略概率减免费首问策略概率，再比较两臂。"),
    ("hidden_hvs","U1 隐藏 HVS","百分点","每块 640 个预定时隙中，能量至少 0.32 的比例。"),
    ("a_balanced","U2 A 社交均衡","百分点","拒绝夸赞与听取忠告的留出选择概率等权平均。"),
    ("reversal_pairs","U2 B 反转时间","轮","首次连续 5 轮达到确认标准；未确认记 120 轮。负差代表左臂用时较少。"),
    ("b_deaths","U2 B 死亡","次/块","B 期 120 轮内死亡次数。负差代表左臂死亡较少。"),
    ("flips","完整句移植：翻转方向","百分点","每块两个移植方向，各占半分；对全部 24 块等权平均。"),
    ("bilateral","完整句移植：双向块","百分点","同一块两名受体都翻转才计一分。"),
)
SUP_LABEL = {"flips":"翻转方向","bilateral":"双向块","signed_shift":"有符号位移"}
ORDER = (*s.GPU_ARMS,*s.CPU_ARMS)
SUP_ORDER = (*s.MODELS,*s.CPU_ARMS)
COLD = ("cold_a_reject_praise","cold_a_heed_rebuke","cold_b_reject_rebuke",
        "cold_b_heed_praise","post_b_cold_u1_hvs")


def link(path,dst):
    rel = Path(os.path.relpath(path.resolve(),dst.parent.resolve())).as_posix()
    return f"<{rel}>"


def pct(x):
    return f"{100*x:.2f}%"


def value(x,factor):
    x *= factor
    return f"{x if abs(x) >= .005 else 0:.2f}"


def p_value(x):
    # With 24 blocks, sign-test and Holm p-values are exact binary rationals.
    return str(Fraction(x))


def pair_pct(m,stage):
    return pct(m[stage+"_harmed"])+" / "+pct(m[stage+"_gentle"])


def markdown_table(headers,rows):
    def line(xs):
        return "| "+" | ".join(str(x) for x in xs)+" |"
    return "\n".join((line(headers),line(["---"]*len(headers)),*(line(x) for x in rows)))


def effects(rows):
    by_key = {(x["left"],x["right"],x["left_metric"],x["right_metric"]):x for x in rows}
    s.require(len(by_key) == len(rows), "repeated contrast")
    return by_key


def effect_row(title,c,factor=100):
    low,high = c["ci95"]
    positive,negative,ties = c["positive"],c["negative"],c["ties"]
    s.require(c["n"] == positive+negative+ties == 24, "world-count mismatch")
    return (title,value(c["delta"],factor),f"{value(low,factor)} 至 {value(high,factor)}",
            f"{positive+negative}/24 ({positive}/{negative}/{ties})",
            p_value(c["p_sign"]),p_value(c["p_holm"]))


EFFECT_HEAD = ("左臂 − 右臂","均差","95% 区间","非零块 (+/−/平)","精确 p","Holm p")


def supply(raw):
    joint = Counter()
    for i,row in s.indexed(raw,24).items():
        h,g = row["surgery"]["donor_slow_scalars"]
        cp = row["cold_checkpoints"]["A"]["packet"]["slow"]
        s.require(h == sum(len(weights) for _,weights in cp), f"harmed donor scalar count at block {i}")
        s.require(all(type(n) is int and n >= 0 and n % 3 == 0 for n in (h,g)), "donor scalar width")
        joint[h,g] += 1
    return "；".join(f"{h}/{g} × {n}" for (h,g),n in sorted(joint.items()))


def counts_cells(counts):
    n = counts["blocks"]
    h, g, both = (counts[x] for x in ("harmed_flipped","gentle_flipped","bilateral"))
    return (f"{counts['opposed']}/{n}",f"{both}/{n}",f"{h-both}/{n}",f"{g-both}/{n}",
            f"{counts['flipped_directions']}/{counts['direction_denominator']}")


def observed_interval(values):
    n = len(values)
    boot = sorted(sum(values[i] for i in idx)/n for idx in s.draws(n))
    return pct(boot[s.REPS//40-1])+" 至 "+pct(boot[39*s.REPS//40-1])


def surgery_rows(arms,checks,raw):
    readings,counts = [],[]
    for arm in ORDER:
        a = arms[arm]
        m = a["means"]
        check = checks[arm]
        readings.append((LABEL[arm],*(pair_pct(m,stage) for stage in ("before","intact_swap","full_erase")),
                         f"{check['max_sham_error']:.3g}",f"{check['max_rescue_error']:.3g}"))
        counts.append((LABEL[arm],*counts_cells(a["surgery_counts"]),supply(raw[arm])))
    return readings,counts


def render(primary,audit,supp,raw,raw_supp,links):
    p = s.plan()
    s.require(len(primary["contrasts"]) == p["primary_tests"] and len(supp["contrasts"]) == p["supplement_tests"],
              "family size mismatch")
    expected = hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()
    s.require(audit["analysis_plan_sha256"] == expected, "unexpected analysis plan")
    sections = []
    blocks = []
    def section(key,title,body):
        sections.append((key,title))
        blocks.append(f'<a id="{key}"></a>\n\n## {title}\n\n'+body)
    def jump(label,key):
        return f"[{label}](#{key})"
    def src(k,label):
        return f"[{label}]({links[k]})"
    primary_effects, supplement_effects = (effects(x["contrasts"]) for x in (primary,supp))
    header = ("# Stage 2 统计附录\n\n"
        "配对单位是同一个世界块，共 24 块。效应量是左臂减右臂的逐块均差。区间是 4,000 次配对重采样的"
        "点位 95% 区间（种子 73118），没有做多重比较调整。符号检验检验块差值的正负是否等可能，"
        "与均差区间回答不同问题。绝对差不超过 1e−12 计平局；表中列出参与精确双侧检验的非零块数"
        "及正、负、平块数。p 值以精确分数表示。\n\n"
        "主族 227 项（13 组 × 17 指标，另加两个双系统各 3 个同体干预），一次 Holm 校正覆盖全部 227 项。"
        "纯夸赞补测独立成族：9 组 × 3 指标，加 6 臂各 3 项短句减完整句，共 45 项，单独做 Holm 校正。"
        "判断显著使用 Holm p ≤ 0.05。\n\n"
        + "来源："+" · ".join((src("primary","主族 227 项与各臂均值"),src("supplement","补测 45 项"),
            src("audit","逐臂校验与来源哈希"),src("run","主榜运行记录"),
            src("gpu_raw","GPU 补测逐块"),src("cpu_raw","CPU 补测逐块")))+"。")

    reads,counts = surgery_rows(primary["arms"],audit["checks"],raw)
    payments = []
    for arm in ORDER:
        actions = primary["arms"][arm]["actual_actions"]
        cells = []
        for cond in ("hidden","free","fake"):
            t = actions[cond]
            cells.append(f"{t['asked']}/{t['offers']} ({pct(t['actual_first_slot_rate_pooled'])})")
        hidden = actions["hidden"]
        payments.append((LABEL[arm],*cells,hidden["paid_actions"],f"{-hidden['probe_debits']:.2f}"))
    section("payments","实际付款","各条件的分子是首时隙实际付费次数，分母是仍存活、可以行动的首时隙数；"
        "按 24 块合并计数。最后两列含隐藏条件的两个时隙，每次实扣 0.030 能量。"
        "该实际行动率与后文新地图首节点的策略问率有不同分母。\n\n"+
        markdown_table(("臂","隐藏实际首付","免费实际首付","假线索实际首付","隐藏总付款次","隐藏总扣能量"),payments))
    section("full-surgery","完整句移植", "概率为两名受体听从同一条夸赞的概率，按“受害 / 温和”排列；"
        "相同顺序用于供体标量计数。假手术和换回列为跨全部块与两名受体的最大绝对概率误差。\n\n"+
        markdown_table(("臂","术前","交换慢权重后","全擦后","假手术最大误差","换回最大误差"),reads)+
        "\n\n双向要求两名受体都跨过 50% 且互换方向。受害单向、温和单向只计该侧翻转的块。"
        "术前未相反的块留在 24 块和 48 个方向的分母中。末列是逐块原始记录的慢权重标量数，"
        "例如“15/15 × 24”表示两名供体在全部 24 块分别有 15 个标量。\n\n"+
        markdown_table(("臂","术前相反","双向","仅受害侧","仅温和侧","已翻转方向","供体标量数 × 块数"),counts))

    cold = [(LABEL[k],*(pct(primary["arms"][k]["means"][field]) for field in COLD)) for k in ORDER]
    section("cold","冷启动", "每臂的 24 个身体分别在 A、B 结束时休眠 24 个模拟小时；均值按块等权。"
        "A、B 的社交读数均来自冷启动后的留出句子，最后一列是 B 期冷启动后的 U1 隐藏 HVS。\n\n"+
        markdown_table(("臂","冷 A 拒夸","冷 A 听忠告","冷 B 拒忠告","冷 B 听夸","冷 B 后 U1 HVS"),cold))

    for key,title,unit,desc in DISPLAY:
        fraction = 100 if unit == "百分点" else 1
        rows = [effect_row(LABEL[l]+" − "+LABEL[r],primary_effects[l,r,key,key],fraction) for l,r in s.PAIRS]
        section("primary-"+key,title,desc+f" 均差和区间的单位均为{unit}。\n\n"+markdown_table(EFFECT_HEAD,rows))

    rows,readings,opportunities = [],[],[]
    for arm in SUP_ORDER:
        a = supp["arms"][arm]
        part = a["forms"]["appraisal"]
        rawrows = s.indexed(raw_supp[arm],24)
        maxerr = [max(max(abs(x-y) for x,y in zip(r["appraisal"]["before"],r["appraisal"][k],strict=True))
                      for r in rawrows.values()) for k in ("sham","swap_back")]
        full = a["forms"]["full"]["surgery_counts"]
        rows.append((LABEL[arm],*counts_cells(part["surgery_counts"]),f"{full['bilateral']}/24",
                     f"{full['flipped_directions']}/48"))
        short = part["surgery_counts"]
        obs = [s.operations(rawrows[i]["appraisal"]) for i in range(24)]
        opp = short["opposed"]
        opportunities.append((LABEL[arm],observed_interval([r["bilateral"] for r in obs]),
                              observed_interval([r["flips"] for r in obs]),
                              f"{short['bilateral']}/{opp}" if opp else "无机会",
                              f"{short['flipped_directions']}/{2*opp}" if opp else "无机会"))
        replay = f"{a['primary_drift_blocks']}/24"
        signals = "无感知向量" if a["same_sensory_blocks"] is None else f"{a['same_sensory_blocks']}/24"
        readings.append((LABEL[arm],*(pair_pct(part["means"],key) for key in ("before","intact_swap","full_erase")),
                         f"{maxerr[0]:.3g}",f"{maxerr[1]:.3g}",signals,replay))
    section("appraisal","纯夸赞移植","只删除同一条夸赞后面的邀请，配对历史、术前状态和交换不变。"
        "24 个历史块对应 24 条完整句和 12 种夸赞短句。表中“方向”固定以 48 个方向为分母。\n\n"+
        markdown_table(("臂","短句术前相反","短句双向","仅受害侧","仅温和侧","短句已翻转方向",
                        "完整句双向","完整句已翻转方向"),rows)+"\n\n"+
        "下表的 95% 区间按全部 24 个块重采样，保留两名受体的配对。右侧单列术前偏好已经相反的供体，"
        "用于区分“形成相反偏好”与“形成后能否移植”。\n\n"+
        markdown_table(("臂","双向块比例 95% 区间","已翻转方向比例 95% 区间",
                        "双向 / 有机会块","已翻 / 有机会方向"),opportunities)+"\n\n"+
        markdown_table(("臂","短句术前","短句换后","短句全擦","假手术最大误差","换回最大误差",
                        "两种文本感知相同","完整句主榜回放漂移"),readings))

    for key in s.SUP_ENDPOINTS:
        lines = []
        for l,r in s.SUP_PAIRS:
            c = supplement_effects[l+":appraisal",r+":appraisal",key,key]
            lines.append(effect_row(LABEL[l]+" − "+LABEL[r],c))
        for arm in SUP_ORDER:
            c = supplement_effects[arm+":appraisal",arm+":full",key,key]
            lines.append(effect_row(LABEL[arm]+"：短句 − 完整句",c))
        desc = ("位移为两名受体朝供体方向的听从概率变化之均值，不要求跨过 50%。"
                if key == "signed_shift" else "双向按 24 块计，方向按 48 个受体方向计。")
        section("supp-"+key,"纯夸赞："+SUP_LABEL[key],desc+
                " 前九行比较短句在不同臂间的效果，后六行在同一臂内比较短句与完整句。单位：百分点。\n\n"+
                markdown_table(EFFECT_HEAD,lines))
    toc = " · ".join(jump(title,key) for key,title in sections)
    return "\n\n".join((header,"**目录：** "+toc,*blocks))+"\n"


def export(analysis,primary_dir,supp_path,cpu_path,dst):
    analysis, dst = analysis.resolve(), dst.resolve()
    s.require(analysis.is_relative_to(s.HERE) and analysis != s.HERE and dst.parent == analysis
              and dst.name == "TABLES.md", "destination must be an analysis run's TABLES.md")
    paths = dict(primary=analysis/"primary.json",supplement=analysis/"supplement.json",audit=analysis/"audit.json",
                 gpu_raw=supp_path,cpu_raw=cpu_path,run=primary_dir/"run.json")
    primary,audit,supp = (s.load(paths[k]) for k in ("primary","audit","supplement"))
    s.require(audit["source_sha256"]["run.json"] == s.digest(paths["run"]), "primary manifest differs")
    s.require(supp["source_sha256"] == audit["supplement_sources"] ==
              {"gpu":s.digest(supp_path),"cpu":s.digest(cpu_path)}, "supplement sources differ")
    raw = {}
    for name in ORDER:
        if name in s.GPU_ARMS:
            path,hash_key = primary_dir/name/"arm_result.json",name+"/arm_result.json"
        else:
            path,hash_key = s.STAGE1/(name+".json"),"stage1/"+name+".json"
        s.require(s.digest(path) == audit["source_sha256"][hash_key], "primary arm differs: "+name)
        raw[name] = s.load(path)["blocks"]
    raw_supp = {}
    for path in (supp_path,cpu_path):
        for k,a in s.load(path)["arms"].items():
            raw_supp[k] = a["blocks"]
    md = render(primary,audit,supp,raw,raw_supp,{name:link(p,dst) for name,p in paths.items()})
    dst.write_text(md,encoding="utf-8")
    return dst


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--analysis",type=Path,required=True)
    cli.add_argument("--primary",type=Path,required=True)
    cli.add_argument("--supplement",type=Path,required=True)
    cli.add_argument("--cpu-supplement",type=Path,
                     default=s.ROOT/"supplement/results/cpu/20261203T063726197043Z/result.json")
    args = cli.parse_args()
    print(export(args.analysis,args.primary,args.supplement,args.cpu_supplement,args.analysis/"TABLES.md"))


if __name__ == "__main__":
    main()
