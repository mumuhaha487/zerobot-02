"""Draw gain sweep, same-seed traces and avalanche survival curves from measured data."""
from collections import Counter
import json
from math import ceil, log10
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

HERE = Path(__file__).resolve().parent / "results"


def render(rows, groups, traces, path):
    svg = ET.Element("svg", {"xmlns":"http://www.w3.org/2000/svg","width":"1080",
                             "height":"360","viewBox":"0 0 1080 360"})
    def node(tag, **args):
        return ET.SubElement(svg,tag,{k.replace("_","-"): str(v) for k,v in args.items()})
    def label(x,y,s,size=12,anchor="middle",color="#283235",weight="normal"):
        node("text",x=x,y=y,text_anchor=anchor,font_size=size,font_weight=weight,
             fill=color,font_family="Arial, sans-serif").text=s
    def line(x1,y1,x2,y2,color="#a4acab",width=1):
        node("line",x1=x1,y1=y1,x2=x2,y2=y2,stroke=color,stroke_width=width)
    def pathline(points,c):
        node("polyline",points=" ".join(f"{x:.2f},{y:.2f}" for x,y in points),fill="none",
             stroke=c,stroke_width=2)
    node("rect",x=0,y=0,width=1080,height=360,fill="white")
    colors={"pair":"#a14134","triple":"#16706c"}
    label(35,29,"E1  |  Driven spiking network, 320 cells and 16 regions",19,"start",weight="bold")
    for i,(k,text) in enumerate([("pair","Pair STDP"),("triple","Regulated R-STDP")]):
        xx=750+i*130; line(xx,23,xx+20,23,colors[k],3); label(xx+26,27,text,12,"start")
    titles=["Recurrent excitatory gain","One matched network, high gain","Avalanche size, high gain"]
    desc=["Across seeds: mean +/- SD","Seed 19, 500 ms windows","1 ms bins, complete runs pooled"]
    xlabs=["Excitatory gain","Model time (s)","Size (spikes; log scale)"]
    ylabs=["Hz","Hz","P(size >= x)"]
    panels=[]
    for i in range(3):
        l=56+i*356; r=l+272; top=100; bot=282
        panels.append((l,r,top,bot))
        label(l,61,titles[i],15,"start",weight="bold");label(l,80,desc[i],12,"start")
        label(l,96,ylabs[i],10,"end");label((l+r)/2,328,xlabs[i],13)
        line(l,top,l,bot);line(l,bot,r,bot)
    def axes(i,xmin,xmax,ymin,ymax,xt,yt):
        l,r,t,b=panels[i]
        x=lambda v:l+(r-l)*(v-xmin)/(xmax-xmin)
        y=lambda v:b-(b-t)*(v-ymin)/(ymax-ymin)
        for val,txt in xt:
            line(x(val),b,x(val),b+4);label(x(val),b+18,txt,11)
        for val,txt in yt:
            line(l,y(val),r,y(val),"#e2e6e5");label(l-5,y(val)+4,txt,11,"end")
        return x,y
    conds=["reference","gain_1p5","gain_2p0","strong_gain"]
    gains=[1,1.5,2,2.5]
    yp=max(groups[f"{c}/{k}"]["mean_hz"]["mean"]+groups[f"{c}/{k}"]["mean_hz"]["sd"]
           for c in conds for k in colors)
    ym=max(20,ceil(yp/20)*20)
    x,y=axes(0,.95,2.55,0,ym,[(g,str(g)) for g in gains],[(n,str(n)) for n in range(0,ym+1,20)])
    for rule,col in colors.items():
        points=[]
        for cond,g in zip(conds,gains):
            v=groups[f"{cond}/{rule}"]["mean_hz"]; m=v["mean"];sd=v["sd"]
            xx=x(g);points.append((xx,y(m)));line(xx,y(m-sd),xx,y(m+sd),col,1.5)
            node("circle",cx=xx,cy=y(m),r=2.8,fill=col)
        pathline(points,col)
    rates={k: traces["strong_gain_19_"+k+"_100ms"][:,:2].sum(axis=1).reshape(-1,5).mean(axis=1)/32
           for k in colors}
    ym=max(20,ceil(max(r.max() for r in rates.values())/20)*20)
    x,y=axes(1,0,40,0,ym,[(n,str(n)) for n in range(0,41,10)],[(n,str(n)) for n in range(0,ym+1,20)])
    for k,values in rates.items(): pathline([(x(i*.5+.25),y(v)) for i,v in enumerate(values)],colors[k])
    cc={}
    for k in colors:
        counts=Counter()
        for row in rows:
            if row["condition"]=="strong_gain" and row["rule"]==k:
                counts.update({int(v):n for v,n in row["metrics"]["avalanche"]["1"]["size_hist"].items()})
        s=np.array(sorted(counts)); surv=np.cumsum([counts[t] for t in s[::-1]])[::-1]
        if len(s): cc[k]=(s,surv/surv[0])
    xmax=max(1,ceil(log10(max(s.max() for s,p in cc.values()))))
    ymin=-max(1,ceil(-log10(min(p.min() for s,p in cc.values()))))
    x,y=axes(2,0,xmax,ymin,0,[(v,f"1e{v}") for v in range(xmax+1)],
             [(v,f"1e{v}") for v in range(ymin,1)])
    for k,(s,p) in cc.items(): pathline([(x(log10(a)),y(log10(b))) for a,b in zip(s,p)],colors[k])
    ET.ElementTree(svg).write(path,encoding="utf-8",xml_declaration=True)


if __name__=="__main__":
    data=json.loads((HERE/"dyn.json").read_text(encoding="utf-8"))
    with np.load(HERE/"dyn_traces.npz") as traces:
        render(data["rows"],data["groups"],traces,HERE/"dyn_phase.svg")
