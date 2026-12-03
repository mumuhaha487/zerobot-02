"""Render the locked contrasts as SVGs and check label geometry in installed Edge."""
import json
import math
from xml.etree import ElementTree as ET

from engine import fingerprint

W=1080
DARK='#152c38'
MUTED='#526674'
C=('#19766f','#b65832')
GRID='#d8e1e2'


class Figure:
    def __init__(self,h,title,subtitle):
        self.h=h
        self.root=ET.Element('svg',xmlns='http://www.w3.org/2000/svg',width=str(W),height=str(h),
                             viewBox=f'0 0 {W} {h}',role='img')
        ET.SubElement(self.root,'title').text=title
        ET.SubElement(self.root,'desc').text=subtitle
        self.rect(0,0,W,h,'#ffffff')
        self.label(38,47,title,26,DARK,weight='700')
        self.label(38,78,subtitle,16,MUTED)
        for i,(name,c) in enumerate(zip(('1.7B','4B'),C)):
            self.rect(855+90*i,30,15,15,c)
            self.label(877+90*i,44,name,16,DARK)

    def node(self,tag,**attrs):
        return ET.SubElement(self.root,tag,{k.replace('_','-'):str(v) for k,v in attrs.items()})

    def rect(self,x,y,w,h,color):
        self.node('rect',x=x,y=y,width=w,height=h,fill=color)

    def line(self,x,y,xx,yy,col=GRID,width=1):
        self.node('line',x1=x,y1=y,x2=xx,y2=yy,stroke=col,stroke_width=width)

    def label(self,x,y,s,size=15,color=DARK,anchor='start',weight='400'):
        self.node('text',x=x,y=y,fill=color,font_size=size,font_weight=weight,text_anchor=anchor,
                  font_family='Segoe UI,Microsoft YaHei,sans-serif').text=str(s)

    def save(self,p):
        ET.indent(self.root)
        ET.ElementTree(self.root).write(p,encoding='utf-8',xml_declaration=True)


def counts(path,title,sub,groups,panels):
    h=160+len(groups)*65
    f=Figure(h,title,sub)
    for j,(name,den,values) in enumerate(panels):
        x=225+420*j; span=290
        f.label(x,118,name,16,DARK,weight='700')
        for t in (0,.25,.5,.75,1):
            xx=x+t*span
            f.line(xx,133,xx,h-30)
        for i,g in enumerate(groups):
            y=164+i*65
            if not j: f.label(38,y+6,g,16)
            for m,col in enumerate(C):
                v=values[i][m]; w=span*v/den; yy=y-12+19*m
                f.rect(x,yy,w,12,col)
                f.label(x+span+12,yy+11,f'{v}/{den}',13,col)
    f.save(path)


def make(out,t2,t4,body):
    files=[]
    arms=['r4_mlp','raw_ridge','raw_yesno','raw_batched','native_zero','native_short96']
    d=[t2[m]['summary'] for m in ('2b','4b')]
    def t2m(k):
        return [[s[a][k] for s in d] for a in arms]
    p=out/'t2_interfaces.svg'
    counts(p,'T2｜同一对句子，两句都答对才算过关','每行是同一读出接口。裸问另列物理批形状，单独控制数值计算的影响。',
           ['原版 48 宽头','低维正则头','裸问 · 原批形','裸问 · 匹配批形','原生 · 空思考','原生 · 96 token'],
           [('整对正确 / 64',64,t2m('pair_exact')),('逐句正确 / 128',128,t2m('correct'))])
    files.append(p)
    budgets=['0','32','64','128']
    d=[t4[m]['budgets'] for m in ('2b','4b')]
    def t4m(k):
        return [[s[a][k] for s in d] for a in budgets]
    p=out/'t4_ledgers.svg'
    counts(p,'T4｜选对出行，不等于算对账本','相同 192 次出行；左图是去偏动作，右图要求信号、路线、路费和余额四项全对。',
           ['空思考','最多 32 token','最多 64 token','最多 128 token'],
           [('动作正确 / 192',192,t4m('correct')),('完整账本 / 192',192,t4m('ledger_exact'))])
    files.append(p)
    f=Figure(495,'身体信息｜配对 HVS 改变量','横线为按留出世界重采样的 95% 区间；右侧为正，竖线为零。')
    keys=[('A_fusion-minus-A_no_body','外置身体交互 − 同头无身体'),
          ('B_text-minus-B_no_body','文本身体 − 无身体'),
          ('B_prefix-minus-B_neutral','连续身体 − 等长固定前缀')]
    series=[(task,label,[body[m,task]['contrasts'][key]['hvs'] for m in ('2b','4b')])
            for task in ('T1','T3') for key,label in keys]
    lo=math.floor(min(v['lo'] for _,_,row in series for v in row)*20)/20
    hi=math.ceil(max(v['hi'] for _,_,row in series for v in row)*20)/20
    lo=min(lo,-.05);hi=max(.05,hi)
    def px(v):return 382+575*(v-lo)/(hi-lo)
    for i in range(round(lo*20),round(hi*20)+1):
        x=px(i/20); f.line(x,112,x,465,'#889b9c' if i==0 else GRID,2 if i==0 else 1)
        f.label(x,104,f'{i/20:+.2f}',13,MUTED,anchor='middle')
    for i,(task,label,row) in enumerate(series):
        y=146+i*55
        f.label(38,y+4,f'{task}   {label}',16)
        for m,v in enumerate(row):
            yy=y-6+m*14
            f.line(px(v['lo']),yy,px(v['hi']),yy,C[m],3)
            f.node('circle',cx=px(v['mean']),cy=yy,r=5,fill=C[m])
    p=out/'body_contrasts.svg'; f.save(p); files.append(p)
    return files


def verify(paths):
    from playwright.sync_api import sync_playwright
    from PIL import Image
    audit={}
    with sync_playwright() as api:
        browser=api.chromium.launch(channel='msedge',headless=True,args=['--disable-gpu','--disable-extensions'])
        page=browser.new_page(viewport={'width':1150,'height':800})
        for p in paths:
            page.goto(p.as_uri())
            svg=page.locator('svg')
            checks=svg.evaluate("""el=>{
              const b=el.viewBox.baseVal, l=[...el.querySelectorAll('text')].map(t=>t.getBBox());
              let clip=0,collide=0;
              l.forEach((a,i)=>{if(a.x<0||a.y<0||a.x+a.width>b.width+1||a.y+a.height>b.height+1)clip++;
                l.slice(0,i).forEach(d=>{if(Math.min(a.x+a.width,d.x+d.width)-Math.max(a.x,d.x)>2 &&
                  Math.min(a.y+a.height,d.y+d.height)-Math.max(a.y,d.y)>2) collide++;});});
              return {labels:l.length,clip,collide};
            }""")
            png=p.with_suffix('.png'); svg.screenshot(path=str(png))
            with Image.open(png) as im: checks['distinct_colors']=len(im.convert('P',palette=Image.Palette.ADAPTIVE).getcolors())
            assert not checks['clip'] and not checks['collide'] and checks['distinct_colors']>24,(p,checks)
            audit[p.name]=dict(**checks,sha256=fingerprint(p),png_sha256=fingerprint(png))
        browser.close()
    return audit
