"""Draw quantitative comparisons directly from result files, without plotting packages."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET

OUT = Path(__file__).resolve().parent / "results"
BLUE, GREEN, DARK, GRID = "#196b96", "#137660", "#172624", "#dae2df"
LABELS = {"full":"Full / 2 tokens", "query":"Query / 0 tokens", "zero":"Feedback off",
          "scrambled":"Feedback shuffled", "text":"Matched text", "body":"Direct MLP"}


def read(name):
    return json.loads((OUT / (name + ".json")).read_text(encoding="utf8"))


def item(parent, tag, **attr):
    return ET.SubElement(parent, tag, {k.replace("_","-"):str(v) for k,v in attr.items()})


def canvas(w,h,title):
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width=str(w),height=str(h),
                      viewBox=f"0 0 {w} {h}",role="img")
    ET.SubElement(root,"title").text=title
    item(root,"rect",x=0,y=0,width=w,height=h,fill="white")
    return root


def label(s,x,y,text,size=15,bold=False):
    item(s,"text",x=x,y=y,fill=DARK,font_family="Arial, sans-serif",font_size=size,
         font_weight=700 if bold else 400).text=text


def line(s,x1,y1,x2,y2,color=GRID,width=1):
    item(s,"line",x1=x1,y1=y1,x2=x2,y2=y2,stroke=color,stroke_width=width)


def save(s,name):
    ET.ElementTree(s).write(OUT/name,encoding="utf-8",xml_declaration=True)


def figures():
    b=read("b2")["summary"]["metrics"]["HVS"]
    t=read("b2_timing")["arms"]
    s=canvas(1000,445,"Two bits of working memory: outcome and latency")
    label(s,24,34,"Two bits of memory: performance versus cost",24,True)
    label(s,24,60,"24 held-out world blocks, one trained controller per arm. Timing is measured on fresh batch-one calls.",14)
    label(s,215,102,"Alive and comfortable (HVS)",16,True)
    label(s,615,102,"Feedback ready (ms)",16,True)
    for x,end in ((215,1),(615,200)):
        for v in (0,.5,1):
            line(s,x+260*v,130,x+260*v,390)
            label(s,x+260*v-4,125,f"{v*end:g}",12)
    for j,(k,name) in enumerate(LABELS.items()):
        y=158+42*j
        label(s,24,y+4,name)
        m=b[k]["mean"]; lo,hi=b[k]["CI95"]; x=215+260*m
        line(s,215+260*lo,y,215+260*hi,y,BLUE,3)
        item(s,"circle",cx=x,cy=y,r=5,fill=BLUE)
        label(s,489,y+4,f"{m:.3f}",14)
        tm=t[k]["feedback_ready_ms"]; x=615+260*tm["p50"]/200
        line(s,615,y,x,y,GREEN,3)
        line(s,x,y,615+260*tm["p95"]/200,y,"#81a89d",2)
        item(s,"circle",cx=x,cy=y,r=5,fill=GREEN)
        label(s,897,y+4,f'{tm["p50"]:.2f}',14)
    label(s,24,421,"Left: mean and 95% block-bootstrap interval. Right: p50 dot and line to p95; budget is 200 ms.",14)
    save(s,"bridge_summary.svg")
    a=read("prior")["summary"]
    s=canvas(880,375,"Matched-target KL on English and Chinese natural text")
    label(s,24,34,"Frozen weights, different next-token distributions",24,True)
    label(s,24,58,"KL(base || condition), nats per natural target. Prefix tokens are not scored.",14)
    x0,scale=220,1500
    for v in [0,.1,.2,.3]:
        x=x0+scale*v
        line(s,x,96,x,295,"#ae562c" if v==.1 else GRID)
        label(s,x-5,89,f"{v:.1f}",12)
    for j,(k,name) in enumerate([("body_00","Continuous"),("text_00","Matched text"),("masked_00","Masked prefix")]):
        y=125+62*j
        label(s,24,y+13,name,15,True)
        for i,lang in enumerate(("en","zh")):
            v=max(0,a[lang][k]["kl_nats"]); yy=y+20*i
            item(s,"rect",x=x0,y=yy-7,width=max(.8,scale*v),height=10,fill=BLUE if i==0 else GREEN)
            label(s,x0+scale*v+7,yy+2,f"{v:.3f}",12)
    label(s,24,327,"Blue: English (198 targets)     Green: Chinese (607 targets)     Orange line: 0.10-nat gate",14)
    label(s,24,351,"The masked control preserves positions but blocks attention to prefix keys.",14)
    save(s,"prior_drift.svg")
    print("Wrote bridge_summary.svg and prior_drift.svg")


if __name__ == "__main__":
    figures()
