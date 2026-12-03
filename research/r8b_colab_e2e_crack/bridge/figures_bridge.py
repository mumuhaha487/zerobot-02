"""Create the bridge comparison figure and full per-seed table from verified scores."""
import argparse
import json
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, ElementTree

from pack_bridge import ARMS, HERE, SEEDS, blob, sha

LABEL = {"m2_pair":"M2 配对", "m2_matched_ce":"M2 匹配 CE", "m2_legacy_ce":"M2 原版 CE",
         "fixed":"固定 4 槽", "none":"无身体", "text":"精确文字"}
COLORS = {"m2_pair":"#007d68", "m2_matched_ce":"#35598b", "m2_legacy_ce":"#65799a",
          "fixed":"#b66e14", "none":"#7c7d80", "text":"#a23e62"}


def elem(node, name, **cfg):
    return SubElement(node,name,{k.replace("_","-"):str(v) for k,v in cfg.items()})


def label(node,x,y,s,size=15,fill="#20292c",weight=400,anchor="start"):
    elem(node,"text",x=x,y=y,font_size=size,fill=fill,font_weight=weight,text_anchor=anchor).text=s


def fmt(metric):
    return f'{metric["mean"]:.4f} [{metric["lo"]:.4f}, {metric["hi"]:.4f}]'


def nums(metric):
    return ", ".join(str(int(x)) for x in metric["numerator_by_seed"])


def figure(results, target):
    width, height = 1220, 112 + 312*len(results)
    root = Element("svg",dict(xmlns="http://www.w3.org/2000/svg",viewBox=f"0 0 {width} {height}",
             width=str(width),height=str(height),role="img"))
    elem(root,"title").text="配对训练与对照：T1 效用、T3 连续难对准确率"
    elem(root,"desc").text="点为三种子平均值，横线为按世界重采样的 95% 区间。"
    g=elem(root,"g",font_family="Microsoft YaHei, Noto Sans CJK SC, Arial, sans-serif")
    elem(g,"rect",x=0,y=0,width=width,height=height,fill="#fff")
    label(g,28,35,"冻结 Qwen3：同场景换身体，决定是否跟着变？",23,weight=700)
    label(g,28,63,"三种子平均 · 95% 区间按 24 个留出世界重采样 · 图中 50% 参照线只用于难对单次准确率",15,fill="#425456")
    columns=((191,415,"T1 效用 HVS","T1","hvs"),(545,769,"T3 难对：单次准确率","T3","collision_trial"),
             (890,1114,"T3 难对：两侧都正确","T3","collision_exact"))
    for idx,(folder,report) in enumerate(results):
        top=90+idx*312
        data=report["tasks"]
        label(g,28,top+21,report["verification"]["model"].split("/")[-1],20,weight=700)
        for x0,x1,title,t,key in columns:
            label(g,x0,top+21,title,16,weight=600)
            for tick in (0,.5,1):
                xx=x0+(x1-x0)*tick
                elem(g,"line",x1=xx,y1=top+34,x2=xx,y2=top+231,
                    stroke="#97a6a8" if key=="collision_trial" and tick==.5 else "#dce2e3",
                    stroke_dasharray="3 4")
                label(g,xx,top+252,f"{int(tick*(54 if key=='collision_exact' else 100))}"
                      + ("" if key=="collision_exact" else "%"),13,fill="#58676a",anchor="middle")
            for i,a in enumerate(ARMS):
                yy=top+48+i*34
                m=data[t]["arms"][a][key]
                xx=lambda v:x0+(x1-x0)*v
                elem(g,"line",x1=xx(m["lo"]),y1=yy,x2=xx(m["hi"]),y2=yy,stroke=COLORS[a],stroke_width=4)
                elem(g,"circle",cx=xx(m["mean"]),cy=yy,r=5,fill=COLORS[a],stroke="#fff",stroke_width=1)
                value=f'{m["mean"]*54:.1f}/54' if key=="collision_exact" else f'{m["mean"]*100:.1f}%'
                label(g,x1+14,yy+5,value,14,weight=600)
        for i,a in enumerate(ARMS):
            yy=top+48+i*34
            elem(g,"rect",x=28,y=yy-6,width=9,height=12,fill=COLORS[a])
            label(g,46,yy+5,LABEL[a],15)
        q=data["T3"]["arms"]["m2_pair"]["collision_exact"]
        note=f'M2 配对：54 个难对整对命中（种子 101、202、303）为 {nums(q)}；难对单次基线为 54/108。'
        label(g,28,top+284,note,15,fill="#35494b")
        elem(g,"line",x1=28,y1=top+303,x2=1192,y2=top+303,stroke="#cdd5d6")
    ElementTree(root).write(target,encoding="utf-8",xml_declaration=True)


def table(results,target):
    lines=["# 8B-2 配对比较","",
        "六臂均使用冻结主干。匹配 CE 与配对 M2 的结构、初始化、训练次序及轮数一致；原版 CE 按 R6B 的配置和轮数重新训练。",
        "区间按 24 个世界配对自助抽样 10,000 次，三个训练种子固定。计数按 101、202、303 排列。",""]
    for folder,report in results:
        cfg=blob(folder/"protocol.json")
        prior=blob(folder/"neutral.json")
        lines += [f'## {cfg["model"]}',"",f'主干版本：`{cfg["revision"]}`。',""]
        for t,d in report["tasks"].items():
            n=48 if t=="T1" else 96
            lines += [f"### {t}（各 {n} 对应翻与不应翻）","",
                      "| 臂 | HVS [95% 区间] | 应翻且方向正确 | 不应翻却误翻 | 原配减交换 HVS [95% 区间] |",
                      "|---|---:|---:|---:|---:|"]
            for a in ARMS:
                v=d["arms"][a]
                lines.append(f'| {LABEL[a]} | {fmt(v["hvs"])} | {nums(v["should_correct"])} | '
                             f'{nums(v["false_flip"])} | {fmt(v["original_minus_swapped"])} |')
            lines += ["","| 配对 M2 减对照 | HVS 差 [95% 区间] |","|---|---:|"]
            for a in ARMS[1:]:
                m=d["paired_differences"]["m2_pair-"+a]["hvs"]
                lines.append(f"| {LABEL[a]} | {fmt(m)} |")
            lines.append("")
        lines += ["### T3 的 54 对连续难点","",
                  "| 臂 | 整对正确 / 54（三种子） | 单次正确 / 108（三种子） | 单次率 [95% 区间] |",
                  "|---|---:|---:|---:|"]
        for a in ARMS:
            v=report["tasks"]["T3"]["arms"][a]
            lines.append(f'| {LABEL[a]} | {nums(v["collision_exact"])} | {nums(v["collision_trial"])} | '
                         f'{fmt(v["collision_trial"])} |')
        lines += ["","### 中性语言头（T3 配对 M2，种子 101）","",
            "| 语料 | 位置 | KL，nat | ΔPPL | 不等 logits 数 |","|---|---:|---:|---:|---:|"]
        for group,langs in prior["summary"].items():
            for lang,arms in langs.items():
                m=arms["m2"]
                lines.append(f'| {group} / {lang} | {m["n_targets"]} | {m["kl_nats"]:.8f} | '
                             f'{m["delta_ppl"]:.8f} | {m["unequal_logits"]} |')
        lines.append("")
    target.write_text("\n".join(lines)+"\n",encoding="utf-8")


def publish(folders):
    results=[]
    for folder in folders:
        verify=blob(folder/"local_verification.json")
        assert verify["statistics_sha256"]==sha((folder/"statistics.json").read_bytes())
        result=folder,blob(folder/"statistics.json")
        results.append(result)
        figure([result],folder/"bridge.svg")
        table([result],folder/"tables.md")
    figure(results,HERE/"bridge_comparison.svg")
    table(results,HERE/"tables.md")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path,nargs="+")
    a=p.parse_args()
    folders=[f.resolve() for f in a.results]
    if any(not f.is_relative_to(HERE.parent) for f in folders):
        raise ValueError("Output must be inside Round 8B")
    publish(folders)
