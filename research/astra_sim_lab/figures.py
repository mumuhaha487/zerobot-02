"""Static scientific figures generated solely from the archived measurements."""
import csv
import gzip
import json
from xml.etree import ElementTree as ET

from experiments import OUT


def main():
    e3, e4 = [json.loads((OUT / f'{key}.json').read_text(encoding='utf-8')) for key in ('e3','e4')]
    with gzip.open(OUT/'e3_trace.csv.gz','rt',encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if r['seed']=='101' and r['mode']=='full']
    svg = ET.Element('svg', xmlns='http://www.w3.org/2000/svg', width='960', height='620',viewBox='0 0 960 620',role='img')
    def add(tag, **attrs): return ET.SubElement(svg,tag,{k.replace('_','-'):str(v) for k,v in attrs.items()})
    def label(x,y,t,sz=15,color='#293238'):
        a=add('text',x=x,y=y,fill=color,font_size=sz,font_family='Segoe UI, Microsoft YaHei, sans-serif'); a.text=t
    def line(x1,y1,x2,y2,color='#a0adb0',w=1): add('line',x1=x1,y1=y1,x2=x2,y2=y2,stroke=color,stroke_width=w)
    add('rect',width=960,height=620,fill='#ffffff')
    label(28,36,'A   一个个体的能量、稳态与点火（Full，留出种子 101）',21)
    L,X,W=116,888,772
    label(35,81,'能量 1.0'); label(55,179,'0.0'); label(37,215,'点火')
    line(L,176,X,176); line(L,76,L,176); line(L,150,X,150,'#efd5d0'); label(X+5,154,'0.26',13)
    path=[]
    for r in rows:
        x=L+W*int(r['t'])/240; e=float(r['obs'].split()[0]); path.append(f'{x:.2f},{176-100*e:.2f}')
        if int(r['fire']): line(x,198,x,213,'#277565',1.8)
    add('polyline',points=' '.join(path),fill='none',stroke='#345c91',stroke_width=2.5)
    for t in (0,16,32,48):
        x=L+W*t/48; label(x-7,236,f'{t} s',13)
    line(L+W/3,75,L+W/3,216,'#ac5147'); label(L+W/3+4,80,'环境翻转',13,'#943f34')
    label(28,288,'B   完整组减去对照组：稳态分差',21)
    label(28,311,'16 对种子；细点为个体，粗线为均差的 95% bootstrap 区间。',14)
    scale=lambda v: 480+760*v
    line(scale(0),325,scale(0),440,'#888888')
    data={m:[r for r in e3['rows'] if r['mode']==m] for m in ('full','scalar','frozen','noise')}
    for j,(m,name) in enumerate([('scalar','标量'),('frozen','冻结'),('noise','断开 FiLM')]):
        y=345+j*39; label(35,y+5,name)
        for i,(a,b) in enumerate(zip(data['full'],data[m])):
            add('circle',cx=scale(a['hvs']-b['hvs']),cy=y+5*(i%3-1),r=2.5,fill='#a8c4bf')
        st=e3['tests'][m]; l,h=st['ci95_boot']; line(scale(l),y,scale(h),y,'#226b60',4); add('circle',cx=scale(st['mean']),cy=y,r=5,fill='#16453e')
    for v in (-.4,-.2,0,.2,.4): label(scale(v)-14,457,f'{v:+.1f}',13)
    label(28,501,'C   清空短期状态后，温和史比陷阱史多大概率接触夸赞？',21)
    for i in range(3):
        x=55+i*305; st=e4['stages'][str(i)]; y=550
        label(x,532,f'探针 {i*4.8:.1f} 至 {(i+1)*4.8:.1f} 秒',14)
        add('rect',x=x,y=y,width=st['mean']*1250,height=14,fill='#a34a38'); label(x,y+42,f"+{st['mean']*100:.1f} 个百分点",17)
    ET.ElementTree(svg).write(OUT/'closed_loop.svg',encoding='utf-8',xml_declaration=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument('--png',action='store_true'); args=parser.parse_args()
    main()
    if args.png:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            browser=p.chromium.launch(channel='msedge',headless=True)
            page=browser.new_page()
            for name in ('closed_loop','dyn_phase'):
                svg=OUT/(name+'.svg')
                if svg.is_file():
                    page.goto(svg.as_uri()); page.locator('svg').first.screenshot(path=str(svg.with_suffix('.png')))
            browser.close()
