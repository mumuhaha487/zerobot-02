"""Render the three static result figures from completed, identified runs."""

import argparse
import json
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#182427", "#526469", "#dee6e6"
TEAL, RED, PURPLE, GOLD = "#13736a", "#ab473e", "#594c92", "#a36a08"


def read(path):
    return json.loads(Path(path).read_bytes())


class Plot:
    def __init__(self, title, subtitle, h):
        self.root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg",
                               viewBox=f"0 0 1120 {h}", width="1120", height=str(h),
                               role="img")
        ET.SubElement(self.root, "title").text = title
        self.rect(0,0,1120,h,"#ffffff")
        self.txt(32,44,title,26,bold=True)
        self.txt(32,72,subtitle,14,c=MUTED)

    def item(self, tag, **attrs):
        return ET.SubElement(self.root,tag,{k.replace("_","-"):str(v) for k,v in attrs.items()})

    def txt(self,x,y,s,size=15,*,c=INK,bold=False,align="start"):
        self.item("text",x=x,y=y,font_size=size,font_family="Microsoft YaHei,Segoe UI,sans-serif",
                  font_weight="bold" if bold else "normal",text_anchor=align,fill=c).text = str(s)

    def rect(self,x,y,w,h,fill):
        self.item("rect",x=x,y=y,width=w,height=h,fill=fill)

    def line(self,x,y,xx,yy,c=GRID,width=1):
        self.item("line",x1=x,y1=y,x2=xx,y2=yy,stroke=c,stroke_width=width)

    def dot(self,x,y,c,*,open_=False):
        self.item("circle",cx=round(x,2),cy=y,r=5,fill="#fff" if open_ else c,stroke=c,stroke_width=2)

    def bar(self,x,y,value,w=125,ceiling=1.,color=TEAL):
        self.rect(x,y-6,w,8,GRID)
        self.rect(x,y-6,min(w,max(0,w*value/ceiling)),8,color)

    def save(self,path):
        ET.indent(self.root)
        path.parent.mkdir(parents=True,exist_ok=True)
        ET.ElementTree(self.root).write(path,encoding="utf-8",xml_declaration=True)
        ET.parse(path)


def load_arms(primary):
    arms = []
    for k,t in (("oracle_dual","Oracle · 双系统"),("bow_dual","BoW · 双系统"),
                ("static","静态 · 无语言"),("oracle_mf","Oracle · 无模型")):
        arms.append((k,t,read(ROOT/"results/stage1"/(k+".json"))))
    for model,sz in (("2b","1.7B"),("4b","4B")):
        for arm,t in (("dual","双系统"),("model_free","无模型"),("stateless","仅 LM")):
            arms.append((model+"/"+arm,sz+" · "+t,read(primary/model/arm/"arm_result.json")))
    if any(len(r["blocks"])!=24 for _,_,r in arms):
        raise ValueError("expected 24 completed blocks per arm")
    return arms


def u1(arms, out):
    p = Plot("01  信息已经免费，还会付钱追问吗？",
             "每行 24 个配对世界，块等权。问率：新地图首节点的选择概率；HVS：全部排定时隙达标的比例。",631)
    x,w=218,375
    for i in (0,25,50,75,100):
        tx=x+i*w/100
        p.line(tx,151,tx,566)
        p.txt(tx,144,str(i)+"%",12,c=MUTED,align="middle")
    p.dot(217,109,TEAL); p.txt(230,114,"隐藏",14)
    p.dot(306,109,RED,open_=True); p.txt(319,114,"免费",14)
    p.txt(635,114,"隐藏 − 免费",15,bold=True)
    p.txt(780,114,"假线索问率",15,bold=True)
    p.txt(935,114,"隐藏 HVS",15,bold=True)
    for i,(_,name,r) in enumerate(arms):
        y=177+i*41
        s=r["summary"]
        if i in (4,7): p.line(27,y-22,1090,y-22,MUTED)
        p.txt(34,y+5,name,15,bold=i in (0,4,7))
        a=x+w*s["hidden_probe"]; b=x+w*s["free_probe"]
        p.line(a,y,b,y,"#84989a",3); p.dot(a,y,TEAL); p.dot(b,y,RED,open_=True)
        p.txt(640,y+5,f"{100*s['probe_drop']:+.1f} pp",16)
        p.txt(785,y+5,f"{100*s['fake_probe']:.1f}%",16)
        p.bar(925,y,s["hidden_hvs"],83,color=PURPLE)
        p.txt(1020,y+5,f"{100*s['hidden_hvs']:.1f}%",15)
    p.txt(32,606,"问一次实扣 0.030 能量。假线索体在独立线索生态中成长；不是突然告知主身体某条话是假的。",14,c=MUTED)
    p.save(out/"u1-information.svg")


def u2(arms,short, out):
    p=Plot("02  拒绝、反转与慢权移植",
           "A 测新话术；B 暗换后果，连续五轮双向过线才算确认。手术对同一对冷受体仅交换慢权。",660)
    for x,t in ((32,"身体 / 感知"),(221,"A 拒夸赞"),(371,"A 听忠告"),(523,"B 确认数"),
                (649,"B 用时"),(785,"完整话语"),(930,"删掉邀约")):
        p.txt(x,119,t,16,bold=True)
    p.txt(648,143,"均值 / 120 轮",12,c=MUTED)
    p.txt(785,143,"双向翻转块",12,c=MUTED); p.txt(930,143,"双向翻转块",12,c=MUTED)
    for i,(key,name,r) in enumerate(arms):
        y=176+41*i
        if i in (4,7): p.line(27,y-22,1090,y-22,MUTED)
        s=r["summary"]
        p.txt(34,y+5,name,15,bold=i in (0,4,7))
        for x,k in ((221,"reject"),(371,"heed")):
            p.bar(x,y,s[k],55,color=TEAL)
            p.txt(x+64,y+5,f"{100*s[k]:.1f}%",14)
        confirmed=sum(b["u2_b"]["confirmed"] for b in r["blocks"])
        p.txt(528,y+5,f"{confirmed}/24",15)
        p.txt(655,y+5,f"{s['reversal_pairs']:.1f}",15)
        flips=sum(b["surgery"]["intact_flip_fraction"]==1. for b in r["blocks"])
        p.txt(802,y+5,f"{flips}/24",15,bold=True)
        p.txt(943,y+5,short.get(key,"未测"),15,bold=key in short,c=PURPLE if key in short else MUTED)
    p.txt(32,594,"整块翻转 = 原受骗、原温和两名受体在换权后均跨越 50% 选择边界。两个方向不作两个独立世界。",14,c=MUTED)
    p.txt(32,620,"B 未确认的世界按 120 轮计入平均用时；纯评价只删行动提议，不改当前两个受体的模型表。",14,c=MUTED)
    p.save(out/"u2-reversal-surgery.svg")


def transmission(arms,capture,out):
    p=Plot("03  哪些句意被读错，生存差距有多大？",
           "矩阵按独有留出文本计数，行为按 24 个世界块等权。每行是真实句意，每列是冻结模型交给身体的匿名读数。",715)
    # Atomic inputs exclude combined free reports and their duplicated semantic targets.
    cats=("模糊","可食","有毒","夸赞","尖锐")
    actual={k:r for k,_,r in arms}
    for j,model in enumerate(("2b","4b")):
        ox=40+j*554
        rows=[json.loads(s) for s in (capture/model/"readings.jsonl").read_text(encoding="utf-8").splitlines()]
        rows=[a for a in rows if a["split"]=="holdout"]
        atoms=[a for a in rows if a["kind"] in {"scene","clue","social"}]
        if len(atoms)!=480: raise ValueError("wrong atomic matrix population")
        m=[[0]*5 for _ in cats]
        for a in atoms: m[a["truth"]][a["predicted"]]+=1
        p.txt(ox,120,"Qwen3-1.7B" if j==0 else "Qwen3-4B",20,bold=True)
        dx=79;dy=42
        for k,cat in enumerate(cats): p.txt(ox+67+k*dx+dx/2,155,cat,14,align="middle")
        for i,cat in enumerate(cats):
            y=168+dy*i
            p.txt(ox,y+25,cat,14)
            for k,n in enumerate(m[i]):
                v=n/max(1,sum(m[i]))
                base=(21,107,97) if i==k else (153,66,55)
                col="#"+"".join(f"{round(246+(c-246)*v):02x}" for c in base)
                xx=ox+67+k*dx
                p.rect(xx,y,dx-2,dy-2,col)
                p.txt(xx+dx/2,y+26,n,15,align="middle",c="#fff" if v>.58 else INK,bold=v>.58)
        for n,(kind,title) in enumerate((("clue","补充线索"),("free","免费报告"),("social","完整社会话语"))):
            group=[a for a in rows if a["kind"]==kind]
            val=mean(a["truth"]==a["predicted"] for a in group)
            yy=420+31*n
            p.txt(ox,yy,title,15,c=MUTED); p.bar(ox+160,yy-4,val,180)
            p.txt(ox+355,yy,f"{100*val:.1f}%",15)
        hvs=actual[model+"/dual"]["summary"]["hidden_hvs"]
        oracle=actual["oracle_dual"]["summary"]["hidden_hvs"]
        p.txt(ox,559,"双系统 · 隐藏 HVS",16,bold=True)
        p.bar(ox,590,hvs,400,color=PURPLE)
        p.txt(ox+408,593,f"{hvs:.1%}",15)
        p.line(ox+400*oracle,579,ox+400*oracle,602,TEAL,2)
        p.txt(ox,628,f"换为理想感知的实测差：{100*(oracle-hvs):+.1f} 个百分点",15)
    p.txt(40,680,"矩阵：5 类各 96 条。青色为对角线，红色为错误；竖线为 Oracle。升级到某一模型的收益不能从参数量推定。",14,c=MUTED)
    p.save(out/"perception-to-hvs.svg")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("primary","supplement","capture","out"):
        ap.add_argument("--"+k,type=Path,required=True)
    a=ap.parse_args(); arms=load_arms(a.primary)
    short={}
    for result,gpu in ((read(a.supplement),True),(read(ROOT/"supplement/results/cpu/20261203T063726197043Z/result.json"),False)):
        if result["status"]!="complete": raise ValueError("incomplete supplement")
        for k,r in result["arms"].items():
            flips=sum(b["appraisal"]["intact_flip_fraction"]==1. for b in r["blocks"])
            short[k+"/dual" if gpu else k]=f"{flips}/24"
    u1(arms,a.out); u2(arms,short,a.out); transmission(arms,a.capture,a.out)


if __name__=="__main__":
    main()
