"""Audit every timing sample and render GPU tail distributions by workload."""
import math
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def produce(data,out):
    from a1_run import stats
    sets = {"normal":("#227666","普通 tick"),"burst":("#bf552c","同步爆发"),
            "all":("#485687","全程")}
    names = {"dense":"逐边扫描","batch":"单迹集中","shard":"单迹均摊",
             "split_batch":"双迹集中","split_shard":"双迹均摊"}
    conditions = sorted(data["conditions"],key=lambda c:(c["workload"]=="izh",c["rate"],list(names).index(c["mode"])))
    root = ET.Element("svg",xmlns="http://www.w3.org/2000/svg",width="900",height="675",viewBox="0 0 900 675")
    def add(tag,**kw):
        return ET.SubElement(root,tag,{k.replace("_","-"):str(v) for k,v in kw.items()})
    def label(x,y,s,**kw):
        add("text",x=x,y=y,font_family="Microsoft YaHei, sans-serif",fill=kw.pop("fill","#263135"),**kw).text=s
    def X(v):
        return 235+(math.log10(v)-math.log10(.025))*235
    add("rect",x=0,y=0,width=900,height=675,fill="white")
    label(28,40,"100K 神经元 / 8M 突触：每组 10,000 步的 GPU p99",font_size=23,font_weight=700)
    label(28,69,"横轴为每 tick 毫秒（对数刻度）；红线标出 1 ms 截止。",font_size=15)
    for j,(mask,(color,title)) in enumerate(sets.items()):
        x=305+125*j
        add("circle",cx=x,cy=97,r=4,fill=color)
        label(x+10,102,title,font_size=14)
    low, high = 116, 602
    for tick in (.025,.05,.1,.25,.5,1,2,4,8):
        x=X(tick)
        add("line",x1=x,x2=x,y1=low,y2=high,stroke="#a52929" if tick==1 else "#d9dede",
            stroke_width=2 if tick==1 else 1)
        label(x,625,str(tick),font_size=12,text_anchor="middle")
    for row,c in enumerate(conditions):
        y=139+40*row
        raw=np.load(out/c["raw"])
        t=raw["tick"]
        assert np.array_equal(t,np.arange(1,10001))
        b, g = raw["burst"], raw["boundary"]
        masks=dict(all=t>0,normal=~b,burst=b,boundary=g,normal_boundary=(~b)&g,
                   burst_boundary=b&g,normal_nonboundary=(~b)&(~g),burst_nonboundary=b&(~g))
        for source,column in (("event","gpu_ms"),("wall","wall_ms")):
            assert np.isfinite(raw[column]).all() and np.all(raw[column]>0)
            for m,mask in masks.items():
                assert stats(raw[column],mask)==c[source][m]
        assert int(raw["spikes"].sum())==c["total_spikes"] and int(raw["post_edges"].sum())==c["post_candidates"]
        kind = "自然" if c["workload"]=="izh" else "受控"
        label(24,y+4,f'{kind} {c["rate"]} Hz · {names[c["mode"]]}',font_size=14)
        for j,(mask,(color,_)) in enumerate(sets.items()):
            x=X(c["event"][mask]["p99_ms"])
            add("circle",cx=f"{x:.2f}",cy=y+5*(j-1),r=4.7,fill=color)
    label(28,658,"普通与爆发分别取条件 p99，不用全程统计掩盖短时峰值。",font_size=14)
    ET.ElementTree(root).write(out/"a1_latency.svg",encoding="utf-8",xml_declaration=True)
    audit = dict(conditions=len(conditions),timing_rows=sum(c["ticks"] for c in conditions),
                 subset_stat_groups=len(conditions)*2*8,passed=True)
    (out/"a1_audit.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf8")
    return audit


if __name__ == "__main__":
    import sys
    out = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/"results"
    print(produce(json.loads((out/"a1.json").read_text(encoding="utf8")),out))
