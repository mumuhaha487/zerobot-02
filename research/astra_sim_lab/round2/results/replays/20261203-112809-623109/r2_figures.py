"""Render behavior.svg from the held-out aggregate and per-block tables."""
import json
import math
from pathlib import Path
from statistics import mean, stdev
import xml.etree.ElementTree as ET

OUT = Path(__file__).resolve().parent / "results"
INK, SUB, GRID = "#162d33", "#455f64", "#d8e3e2"
TEAL, BLUE, RED, GOLD = "#126b65", "#28599a", "#aa503b", "#916215"
DELAYS = ("200", "1000", "4000")
LIB = [("full", "Full plastic SNN", TEAL), ("ctrnn", "Continuous RNN", BLUE),
       ("short", "Short trace SNN", RED), ("misaligned", "Misaligned TD", GOLD),
       ("stabilizer", "Stabilizer only", "#666486"), ("scalar", "Stateless scalar", "#485d65")]
N = 32
T95 = 2.0395134464


def el(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k.replace("_", "-"):str(v) for k,v in attrs.items()})


def label(parent,x,y,value,size=14,weight=400,color=INK,anchor="start"):
    t = el(parent,"text",x=x,y=y,font_size=size,font_weight=weight,fill=color,text_anchor=anchor)
    t.text = value


def line(g,x1,y1,x2,y2,color=GRID,width=1):
    return el(g,"line",x1=x1,y1=y1,x2=x2,y2=y2,stroke=color,stroke_width=width)


def build():
    data = json.loads((OUT/"a2_inference.json").read_text(encoding="utf-8"))
    d4 = json.loads((OUT/"d4.json").read_text(encoding="utf-8"))
    assert set(DELAYS)==set(data) and len(d4["seeds"])==N
    doc = ET.Element("svg",xmlns="http://www.w3.org/2000/svg",width="1080",height="870",
                     viewBox="0 0 1080 870",role="img")
    el(doc,"title").text = "Round 2 held-out behavior: delayed credit and outcome devaluation"
    el(doc,"desc").text = ("Six matched-scale line plots show mean survival for three reward delays. "
        "Two aligned dot plots separate physical survival from selection of the locked action sequence.")
    el(doc,"rect",width=1080,height=870,fill="#ffffff")
    body=el(doc,"g",font_family="Arial, Helvetica, sans-serif")
    label(body,36,42,"Behavior on held-out seed blocks",27,700)
    label(body,36,67,"Point estimates are block means. Whiskers show pointwise 95% t intervals across 32 blocks.",15,400,SUB)
    line(body,36,86,1044,86)
    label(body,36,119,"A2   Survival under delayed reward",20,700)
    label(body,36,143,"HVS (higher is better). Shared vertical scale; reward delay in seconds on a log horizontal scale.",14,400,SUB)
    for i,(key,title,color) in enumerate(LIB):
        left = 36 + i%3*342
        top = 168 + i//3*154
        g=el(body,"g",id=f"a2-{key}")
        label(g,left,top+12,title,16,700,color)
        x0=left+45
        x1=left+298
        y=lambda h:top+105-(h-.69)/.24*82
        x=lambda s:x0+math.log(s/.2)/math.log(20)*(x1-x0)
        for tick in (.70,.80,.90):
            yy=y(tick)
            line(g,x0-4,yy,x1+4,yy)
            label(g,x0-9,yy+4,f"{tick:.2f}",11,400,SUB,"end")
        points=[]
        for delay in DELAYS:
            val=data[delay]["groups"][key]["hvs"]
            assert val["n"]==N
            p,err=val["mean"],T95*val["sd"]/math.sqrt(N)
            assert .69<=p-err<=p+err<=.93
            points.append((x(int(delay)/1000),y(p),p,err,int(delay)/1000))
        el(g,"polyline",points=" ".join(f"{xx:.3f},{yy:.3f}" for xx,yy,*_ in points),
           fill="none",stroke=color,stroke_width="2.4")
        for xx,yy,p,err,delay in points:
            lo,hi=y(p-err),y(p+err)
            line(g,xx,hi,xx,lo,color,1.5)
            line(g,xx-3.8,hi,xx+3.8,hi,color,1.5)
            line(g,xx-3.8,lo,xx+3.8,lo,color,1.5)
            el(g,"circle",cx=xx,cy=yy,r=3.4,fill=color)
            anchor="start" if delay==.2 else ("end" if delay==4 else "middle")
            label(g,xx,hi-6,f"{p:.3f}",12,600,INK,anchor)
            label(g,xx,top+125,f"{delay:g} s",12,400,SUB,"middle")
    line(body,36,472,1044,472)
    label(body,36,505,"D4   Physical outcome and choice of the locked sequence",20,700)
    seq=" then ".join(str(x) for x in d4["locked_sequence"])
    label(body,36,529,f"Sequence: {seq}. Choice frequency is measured in separate, unrewarded start-state probes.",14,400,SUB)
    arms=[("full","Full world"),("blocked","Prefix blocked"),("sham","Sham block"),("devalued","Outcome devalued")]
    for key,left,title,color in (("hvs",230,"Survival score (HVS)",BLUE),
                                 ("sequence",678,"Sequence choice probability",TEAL)):
        g=el(body,"g",id=f"d4-{key}")
        width=298
        label(g,left,565,title,16,700,color)
        for tick in (0,.25,.5,.75,1):
            xx=left+width*tick
            line(g,xx,586,xx,763)
            label(g,xx,782,f"{tick:g}",12,400,SUB,"middle")
        for j,(arm,display) in enumerate(arms):
            yy=603+j*47
            if key=="hvs":
                label(g,36,yy+5,display,15,600)
            rows=d4["arms"][arm]
            assert len(rows)==N
            v=[r["hvs"] if key=="hvs" else r["seq_num"]/r["probe_n"] for r in rows]
            m=mean(v)
            err=T95*stdev(v)/math.sqrt(N)
            l,r=left+width*(m-err),left+width*(m+err)
            line(g,l,yy,r,yy,color,2)
            line(g,l,yy-4,l,yy+4,color,1.5)
            line(g,r,yy-4,r,yy+4,color,1.5)
            el(g,"circle",cx=left+width*m,cy=yy,r=5,fill=color)
            label(g,left+width+16,yy+5,f"{m:.3f}",14,600)
    line(body,36,805,1044,805)
    label(body,36,832,"Sources: a2_inference.json (4100-4131) and d4.json (4400-4431). Samples are seed blocks, not windows.",13,400,SUB)
    ET.indent(doc)
    dest=OUT/"behavior.svg"
    ET.ElementTree(doc).write(dest,encoding="utf-8",xml_declaration=True)
    parsed=ET.parse(dest).getroot()
    ns={"s":"http://www.w3.org/2000/svg"}
    assert len(parsed.findall(".//s:polyline",ns))==6
    assert len(parsed.findall(".//s:circle",ns))==26
    print("Behavior figure: 18 A2 means and 8 D4 means.",flush=True)


if __name__=="__main__":
    build()
