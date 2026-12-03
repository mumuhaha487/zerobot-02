"""Produce the CPU-only Chinese diagnostic appendix from three completed real runs."""

import argparse
from collections import defaultdict
import os
from pathlib import Path, PureWindowsPath
import statistics as st
from urllib.parse import quote

from items import ROOT, metrics
from replay import (ReadOnlyBridge, SCENARIOS, VECTORS, check_imports, e, g, limit_cpu,
                    load, mapping_for, read_rows, verify_primary)
from supplement import probe

LABELS = ("场景", "可食", "有毒", "夸赞", "尖锐评价")
KINDS = {"scene":"隐藏场景", "clue":"单独线索", "free":"免费场景＋线索",
         "social":"完整评价＋提议", "appraisal":"纯评价"}
NAMES = {"oracle_u1":"修复整个 U1", "oracle_u2":"修复整个 U2",
         "repair25":"修复约 25% 错键", "repair50":"修复约 50% 错键",
         "repair75":"修复约 75% 错键", "oracle_all":"修复全部错键"}


def pct(x):
    return f"{100*x:.1f}%"


def pp(x):
    return f"{100*x:+.1f}"


def frac(n, d):
    return f"{n}/{d} ({pct(n/d)})" if d else "无"


def link(src, dest):
    return quote(Path(os.path.relpath(src,dest.parent)).as_posix(),safe="/.:")


def table(lines, headings, rows):
    lines += ["", "| "+" | ".join(headings)+" |", "|"+"---|"*len(headings)]
    lines.extend("| "+" | ".join(map(str,r))+" |" for r in rows)
    lines.append("")


def corr(a,b):
    if len(set(a)) < 2 or len(set(b)) < 2:
        return "无变异"
    return f"{st.correlation(a,b):+.3f}"


def ref_max(a, b):
    return max(abs(x-y) for k in ("before","sham","intact_swap","swap_back","full_erase")
               for x,y in zip(a[k],b[k],strict=True))


def donors(rows, supplementary, primary, blocks=24):
    lookup = {r["text"]:r for r in rows}
    recorded, _ = mapping_for(rows,"recorded")
    fixed = ReadOnlyBridge(recorded)
    result = []
    for b in range(blocks):
        inp = probe.texts(b)
        orig = supplementary["blocks"][b]
        if orig["block"] != b or any(orig[k]["text"] != tx for k,tx in inp.items()):
            raise ValueError("supplementary block or locked test text mismatch")
        pair, packet = probe.grow("dual",fixed,b)
        measured, hashes = probe.operate(pair,fixed,b)
        # Same two actual recipients. Only the two terminal positive appraisal
        # readings become channel 3. No model reads a target, no body relearns.
        repaired = ReadOnlyBridge({v:3 for v in inp.values()})
        healed, same_hashes = probe.operate(pair,repaired,b)
        if (hashes != same_hashes or any(lookup[tx]["truth"] != 3 for tx in inp.values())
                or ref_max(healed["appraisal"],healed["full"]) != 0
                or packet != primary["blocks"][b]["cold_checkpoints"]["A"]["packet"]
                or ref_max(measured["full"],primary["blocks"][b]["surgery"]) > 1e-12):
            raise ValueError(f"fixed-donor control failed at primary block {b}")
        d = {"block":b, "corrected":healed["appraisal"]["intact_flip_fraction"],
             "corrected_opposed":healed["appraisal"]["opposed_donors"],
             "supplement_packet_match":orig["donor_packet_sha256"]==hashes,
             "supplement_control_clean":orig["primary_replay"]["clean"]}
        for k in inp:
            r = lookup[inp[k]]
            if not orig[k]["sensory"] or tuple(orig[k]["sensory"]) not in VECTORS:
                raise ValueError(f"invalid supplementary sense at block {b}/{k}")
            p = VECTORS.index(tuple(orig[k]["sensory"]))
            d[k] = dict(symbol=p, captured_symbol=r["predicted"], matches_capture=p==r["predicted"],
                        opposed=orig[k]["opposed_donors"], flips=orig[k]["intact_flip_fraction"],
                        cpu_flips=measured[k]["intact_flip_fraction"],
                        max_probability_error=ref_max(orig[k],measured[k]))
        d["same"] = d["full"]["symbol"]==d["appraisal"]["symbol"]
        result.append(d)
    return result


def examples(by_model):
    groups = {m:defaultdict(list) for m in by_model}
    twins = {m:defaultdict(list) for m in by_model}
    for m, rows in by_model.items():
        for r in rows:
            if r["split"] == "holdout":
                groups[m][r["kind"],r["template"]].append(r)
                twins[m][r["pair_id"] or r["text_sha256"]].append(r)
    selected = []
    for m in g.MODELS:
        for k in KINDS:
            options = []
            for (kind,t),vals in groups[m].items():
                if kind != k:
                    continue
                wrong = [r for r in vals if r["truth"] != r["predicted"]]
                if wrong:
                    options.append((-len(wrong)/len(vals),t,len(wrong),len(vals),
                                    min(wrong,key=lambda r:r["text_sha256"])))
            if options:
                _,t,n,d,r = min(options, key=lambda opt:opt[:2])
                selected.append((f"{m} · {KINDS[k]} · 模板 {t} 错 {n}/{d}", [r]))
            else:
                selected.append((f"{m} · {KINDS[k]} · 全部正确", []))
    for k in KINDS:
        options = []
        for key,a in twins["2b"].items():
            if a[0]["kind"]!=k:
                continue
            b = twins["4b"][key]
            a,b = (sorted(z,key=lambda r:r["text_sha256"]) for z in (a,b))
            if [r["text"] for r in a] != [r["text"] for r in b]:
                raise ValueError("models saw different examples")
            n = sum(x["predicted"]!=y["predicted"] for x,y in zip(a,b))
            if n:
                options.append((-n, min(r["text_sha256"] for r in a),a))
        if options:
            n,_,stimuli = min(options,key=lambda opt:opt[:2])
            selected.append((f"模型分歧 · {KINDS[k]} · 有分歧的组数 {len(options)}，示例差 {-n} 句",
                             sorted(stimuli,key=lambda r:r["truth"])))
        else:
            selected.append((f"模型分歧 · {KINDS[k]} · 两模型逐句一致",[]))
    return selected


def validate(capture, replay, supplement):
    cap = load(capture/"capture.json")
    rep = load(replay/"replay.json")
    sub = load(supplement)
    sub_hash = {PureWindowsPath(k).as_posix():v for k,v in sub["primary_sha256"].items()}
    if len(sub_hash) != len(sub["primary_sha256"]):
        raise ValueError("duplicate supplementary primary hash paths")
    main = Path(cap["primary_run"]).resolve()
    index, _, _ = verify_primary(main,Path(cap["profile_5a"]))
    if (any(x["status"]!="complete" for x in (cap,rep,sub)) or
            [x["execution"] for x in (cap,rep,sub)]!=[
                "stage2_diagnostic_gpu","stage2_diagnostic_cpu_counterfactual","gpu"] or
            Path(sub["primary_run"]).resolve()!=main or Path(rep["capture"]).resolve()!=capture or
            rep["capture_sha256"]!=g.digest(capture/"capture.json") or
            sub_hash["run.json"]!=cap["primary_index_sha256"] or
            cap["primary_index_sha256"]!=g.digest(main/"run.json") or
            cap["lock"]!=index["lock"] or
            not sub["interface_evidence"]==cap["interface_evidence"]==index["interface_evidence"] or
            not sub["interfaces"]==cap["interfaces"]==index["interfaces"] or sub["lock"]!=probe.seal()):
        raise ValueError("capture, replay and supplement must be complete and refer to the same primary")
    rows, primary = {}, {}
    for m in g.MODELS:
        path = main/m/"dual"/"arm_result.json"
        if (rep["models"][m]["primary_blocks_exact"]!=24 or
                not set(SCENARIOS)<=rep["models"][m]["scenarios"].keys() or
                cap["primary_dual_sha256"][m]!=g.digest(path) or
                sub_hash[path.relative_to(main).as_posix()]!=g.digest(path) or
                len(sub["arms"][m]["blocks"])!=24 or sub["models"][m]!=index["models"][m] or
                any(cap["models"][m].get(k)!=v for k,v in index["models"][m].items()) or
                cap["models"][m]["files_sha256"]["readings.jsonl"]!=g.digest(capture/m/"readings.jsonl")):
            raise ValueError(f"incomplete scenarios or incompatible model/primary: {m}")
        rows[m] = read_rows(capture,m)
        primary[m] = load(path)
    return rows,primary,rep,sub


def classification(out, rows, output, capture):
    out += ["## 听懂了哪些话", "",
            "留出主榜有 1,248 个不同文本；每个文本等权。另有 12 条纯夸赞和 12 条纯贬斥，单独计分。训练词典的 480 条完整文本和 24 条纯评价也有冻结读数。付费线索按可询问的全部句子统计，不按身体实际付费次数加权。",
            "", "A/B/C/D/E 分别为场景、可食、有毒、夸赞、贬斥。下表预测计数按此顺序；时间是清空上下文、模型已载入时的单次缓存未命中墙钟（毫秒）。"]
    for m in g.MODELS:
        out += [f"### {m.upper()}", ""]
        sm = metrics(rows[m])
        sm_all = sm["all_texts"]["miss_wall_ns"]
        out.append(f"全部 {sm_all['n']:,} 个唯一键的 p50/p95：{sm_all['p50']/1e6:.1f}/{sm_all['p95']/1e6:.1f} ms。"
                   f" [逐句分数]({link(capture/m/'readings.jsonl',output)}) · "
                   f"[逐模板、逐块原始计数]({link(capture/m/'metrics.json',output)}) · "
                   f"[全部失败原文]({link(capture/m/'failures.jsonl',output)})")
        cond = []
        for k,ids in (("scene",(0,)),("clue",(1,2)),("free",(1,2)),("social",(3,4)),("appraisal",(3,4))):
            for zi in ids:
                key = f"holdout/{k}/truth/{zi}"
                z, name = sm[key], ("付费后可见线索" if k=="clue" else KINDS[k])
                t=z["miss_wall_ns"]
                cond.append((f"{name} · {LABELS[zi]}",frac(z["n_correct"],z["n"]),
                             " / ".join(map(str,z["confusion"][zi])),
                             f"{t['p50']/1e6:.1f} / {t['p95']/1e6:.1f}"))
        table(out,("留出输入与真值","读对","预测 A/B/C/D/E（计数）","p50/p95 ms"),cond)
        z = sm["holdout/primary"]
        out.append("完整主榜留出混淆矩阵（含免费组合，不含纯评价；行真值、列预测）：")
        table(out,("真值／预测",*LABELS),[(LABELS[i],*v) for i,v in enumerate(z["confusion"])])
        out.append("反义双胞胎只有两句都读对才得分。场景没有反义对。")
        table(out,("输入","两句均对／总对数","单句读对／总句数"),[
            (KINDS[k],frac(x["both_correct"],x["pairs"]),frac(x["n_correct"],x["n"]))
            for k in ("clue","free","social","appraisal") for x in [sm["holdout/"+k]]])


def failure_section(out, rows):
    out += ["## 错在哪里", "",
            "取句规则：每个模型的每类输入，取错误率最高的模板，同率取编号小者；再取该模板失败句中 SHA-256 最小者。模型分歧按反义对（无双胞胎的场景按单句）计，先取两模型预测不同的句数最多的一组，同数取组内最小文本哈希。以下覆盖零错和零分歧类别。"]
    index = {m:{r["text"]:r for r in rows[m]} for m in g.MODELS}
    for title,items in examples(rows):
        out += ["", f"**{title}**"]
        for r in items:
            pred = [LABELS[index[m][r["text"]]["predicted"]] for m in g.MODELS]
            out += ["",f"> {r['text']}","", f"真值：{LABELS[r['truth']]}；2B：{pred[0]}；4B：{pred[1]}。"]


def outcomes(out, rows, primary, rep, sub):
    out += ["## 听懂以后，身体改变了什么", "",
            "HVS 是全部排定时隙中能量达标的比例。完整移植的分母为每块一对供体、两个受体方向；只有移植前形成相反偏好，该块才有资格产生翻转。以下比较锁定身体、世界种子和价格，改变的只有文本读数。"]
    for m in g.MODELS:
        arm = primary[m]
        r = rep["models"][m]
        s = arm["summary"]
        out += ["",f"### {m.upper()}", "",
                f"冻结读数重放和主榜的 24 块逐值相同。原身体：隐藏 HVS {pct(s['hidden_hvs'])}，"
                f"免费 HVS {pct(s['free_hvs'])}，完整移植翻转 {pct(s['flips'])}。"]
        out += ["", "动作链：首步追问按实际存活的机会计；安全采集、有毒绕开只在追问后的第二个时隙计，对照的是资源的真实后果。HVS 的分母还包含死亡后的排定时隙。"]
        action = []
        for name,key in (("隐藏","u1_hidden"),("免费","u1_free"),("假线索","u1_fake")):
            blocks = [b[key] for b in arm["blocks"]]
            def tally(n):
                return sum(b[n] for b in blocks)
            action.append((name,frac(tally("asked"),tally("offers")),
                           frac(tally("safe_take"),tally("safe_seen")),
                           frac(tally("poison_skip"),tally("poison_seen")),
                           pct(st.mean(b["hvs"] for b in blocks))))
        table(out,("世界","实际首步追问","追问后安全采集","追问后有毒绕开","HVS"),action)
        hidden, free, paid, hidden_hvs, free_hvs = [],[],[],[],[]
        for b in arm["blocks"]:
            subset = [x for x in rows[m] if x["split"]=="holdout" and x["block"]==b["block"]]
            for k,target in (("scene",hidden),("clue",paid),("free",free)):
                target.append(st.mean(x["truth"]==x["predicted"] for x in subset if x["kind"]==k))
            hidden_hvs.append(b["u1_hidden"]["hvs"])
            free_hvs.append(b["u1_free"]["hvs"])
        out.append(f"24 块内，场景正确率与隐藏 HVS 的 Pearson r = {corr(hidden,hidden_hvs)}，"
                   f"单独线索正确率与隐藏 HVS 的 r = {corr(paid,hidden_hvs)}，"
                   f"免费组合正确率与免费 HVS 的 r = {corr(free,free_hvs)}。这些是共用文本及世界的块间相关，不能单独归因。")
        out += ["", f"反事实从相同初始身体重新成长。表中为与原身体的百分点差及 95% 配对世界块重采样区间，"
                f"错键总数 {r['wrong_primary_texts']}。"]
        lines = []
        for scenario in SCENARIOS:
            snap = r["scenarios"][scenario]
            vals = []
            for key in ("hidden_hvs","free_hvs","intact_flip_fraction"):
                v = snap["metrics"][key]
                lo,hi = v["ci95_paired_blocks"]
                vals.append(f"{pp(v['mean_paired_delta'])} [{pp(lo)}, {pp(hi)}]")
            lines.append((NAMES[scenario],snap["n_repaired"],*vals))
        table(out,("修复条件","改正键数","隐藏 HVS","免费 HVS","完整移植翻转"),lines)
        full = r["scenarios"]["oracle_all"]["metrics"]
        out.append("全部语义修复后的实得成绩："
                   f"隐藏 HVS {pct(full['hidden_hvs']['corrected'])}，免费 HVS {pct(full['free_hvs']['corrected'])}，"
                   f"完整翻转 {pct(full['intact_flip_fraction']['corrected'])}。以 100% 为指标上界，"
                   f"隐藏 HVS 和完整翻转的绝对剩余空间分别为 {100*(1-s['hidden_hvs']):.1f}、{100*(1-s['flips']):.1f} 个百分点。")
        donor_section(out,donors(rows[m],sub["arms"][m],arm))
    out += ["", "这些百分比对应具体的分层错键掩码，包含训练和测试两阶段的修复，区间不涵盖换一种纠错掩码的变化。8B、14B 未实测：只有在恰好改正相同键、其他输出不变时，对应行才能当作条件估计。"]


def donor_section(out, d):
    n = len(d)
    out += ["", "**删掉提议：同一供体如何听夸赞**", "",
            f"每块使用相同两名供体和同一句夸赞的两种版本。{n} 条完整话对应 {len({probe.texts(x['block'])['appraisal'] for x in d})} 条不同正评价；短句跨块复用。"
            f"补测中 {sum(x['same'] for x in d)}/{n} 块的完整话与短句触发同一符号。"]
    aggregate = []
    for name,group in (("全部",d),("两种读数相同",[x for x in d if x["same"]]),
                       ("两种读数不同",[x for x in d if not x["same"]]),
                       ("两句均读为夸赞",[x for x in d if x["same"] and x["full"]["symbol"]==3]),
                       ("两句相同但均读错",[x for x in d if x["same"] and x["full"]["symbol"]!=3]),
                       ("完整正确、短句读错",[x for x in d if x["full"]["symbol"]==3 and not x["same"]]),
                       ("完整读错、短句正确",[x for x in d if x["appraisal"]["symbol"]==3 and not x["same"]]),
                       ("两句都错、且符号不同",[x for x in d if not x["same"] and 3 not in (
                           x["full"]["symbol"],x["appraisal"]["symbol"])])):
        if not group:
            aggregate.append((name,0,"无","无","无","无"))
            continue
        cols = []
        for k in ("full","appraisal"):
            cols += [frac(sum(x[k]["opposed"] for x in group),len(group)),
                     frac(round(2*sum(x[k]["flips"] for x in group)),2*len(group))]
        aggregate.append((name,len(group),*cols))
    table(out,("供体组","块数","完整：原先相反","完整：成功方向","短句：原先相反","短句：成功方向"),aggregate)
    p = st.mean(x["corrected"] for x in d)
    raw = [st.mean(x[k]["cpu_flips"] for x in d) for k in ("full","appraisal")]
    mismatch = sum(not x[k]["matches_capture"] for x in d for k in ("full","appraisal"))
    maxerr = max(x[k]["max_probability_error"] for x in d for k in ("full","appraisal"))
    clean = sum(x["supplement_control_clean"] for x in d)
    out += [f"补测原完整话与主榜的 A 存档及手术概率核对通过 {clean}/{n} 块。"
            f"两次独立语言测量（补测 vs 逐句冻结读数）的符号差异 {mismatch}/{2*n}；"
            f"CPU 复建与补测两供体包哈希相同 {sum(x['supplement_packet_match'] for x in d)}/{n} 块，五种手术状态的接受概率最大差 {maxerr:.3g}。所有块均纳入。",
            "", f"只修正手术时的夸赞读数、保留真实成长经历：CPU 原完整话翻转 {pct(raw[0])}、原短句 {pct(raw[1])}；"
            f"将最后输入固定为夸赞符号后两者均为 {pct(p)}（分别 {pp(p-raw[0])}、{pp(p-raw[1])} 个百分点），"
            f"{sum(x['corrected_opposed'] for x in d)}/{n} 对供体此时在手术前偏好相反。"
            "此前的全程修复表同时影响如何学习和如何听手术句，二者是不同干预。", "",
            "逐块：两种符号取自真实补测；“相反”要求受骗供体接受概率低于 0.5、温和供体高于 0.5。方向数为两个受体中翻转的个数。"]
    table(out,("块","完整→短句","同符号","相反（完整/短）","方向（完整/短）","固定供体纠正后方向"),[
        (x["block"],f"{LABELS[x['full']['symbol']]} → {LABELS[x['appraisal']['symbol']]}",
         "是" if x["same"] else "否",
         "/".join("是" if x[k]["opposed"] else "否" for k in ("full","appraisal")),
         "/".join(str(round(2*x[k]["flips"])) for k in ("full","appraisal")),
         round(2*x["corrected"])) for x in d])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("capture","replay","supplement"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--output",type=Path)
    a = p.parse_args()
    limit_cpu()
    check_imports()
    capture,replay,supplement = (x.resolve() for x in (a.capture,a.replay,a.supplement))
    if supplement.is_dir():
        supplement = supplement/"result.json"
    output = (a.output or replay/"FINDINGS.md").resolve()
    if output.suffix.lower()!=".md":
        p.error("--output must be a Markdown file")
    rows,primary,rep,sub = validate(capture,replay,supplement)
    out = ["# Stage 2 语言诊断：读懂、活下来和移植偏好", "",
           f"[逐句冻结测量]({link(capture/'capture.json',output)}) · "
           f"[24 块纠错重放]({link(replay/'replay.json',output)}) · "
           f"[独立删句手术]({link(supplement,output)})", ""]
    classification(out,rows,output,capture)
    outcomes(out,rows,primary,rep,sub)
    failure_section(out,rows)
    check_imports()
    output.parent.mkdir(parents=True,exist_ok=True)
    temp = output.with_suffix(".md.partial")
    temp.write_text("\n".join(out)+"\n",encoding="utf-8")
    temp.replace(output)
    print(output,flush=True)


if __name__=="__main__":
    main()
