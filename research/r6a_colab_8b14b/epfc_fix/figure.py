"""Render the same row of sensory and body measurements on four aligned scales."""
import json
import os
from pathlib import Path
import tempfile
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
SVG = HERE/'EPFC_COMPARISON.svg'
LABELS = {'raw_p0':'P0 原始','conventional_p0':'P0 常规校准','p0_a':'P0 EPFC-A',
          'p0_b':'P0 EPFC-B','raw_p1':'P1 原始','conventional_p1':'P1 常规校准',
          'p1_a':'P1 EPFC-A','p1_b':'P1 EPFC-B','hybrid':'跨预算 Hybrid',
          'conventional':'P0 常规校准'}
def basis(model, key):
    old = {'raw_p0':'p0','conventional_p0':'p1_cal','raw_p1':'p1_think',
           'conventional_p1':'p1_think_cal'}
    if model=='4b' and key=='raw_p0':
        return 'r5b/4b/p0/dual'
    if model=='8b' and key in old:
        return 'r6a/8b/'+old[key]+'/dual'
    return f'r7/{model}/{key}/dual'

def rows(summary):
    for model in ('8b','4b'):
        path = HERE/'inputs'/model/'perception.json'
        if not path.is_file():
            continue
        cases = json.loads(path.read_bytes())['cases']
        order = (list(LABELS)[:-1] if model=='8b' else ['raw_p0','conventional','p0_a','p0_b'])
        for key in order:
            arm = summary['arms'][basis(model,key)]
            yield model,key,cases[key],arm

def render(data):
    starts = [208,440,672,915]
    widths = [146,146,151,150]
    metrics = [('隐藏场景识别','正确 / 96',0,100,(0,50,100)),
               ('付费线索识别','正确 / 192',0,100,(0,50,100)),
               ('信息去价值化','隐藏首问减免费首问，pp',-50,100,(-50,0,50,100)),
               ('隐藏 HVS','全部排定时隙，%',0,100,(0,50,100))]
    w,h=1160,197+30*len(data)+24
    root=ET.Element('svg',xmlns='http://www.w3.org/2000/svg',width=str(w),height=str(h),
                    viewBox=f'0 0 {w} {h}',role='img')
    ET.SubElement(root,'title').text='EPFC：同一张读数表下的感知、追问与生存'
    def el(name,**attrs):
        return ET.SubElement(root,name,{k.replace('_','-'):str(v) for k,v in attrs.items()})
    def txt(x,y,s,size=13,fill='#263435',anchor='start',weight='400'):
        el('text',x=x,y=y,fill=fill,text_anchor=anchor,font_size=size,font_weight=weight,
           font_family='Microsoft YaHei, Noto Sans CJK SC, sans-serif').text=s
    def line(x1,y1,x2,y2,color='#dee4e3',**kwargs):
        el('line',x1=x1,y1=y1,x2=x2,y2=y2,stroke=color,**kwargs)
    def xat(i,v):
        lo,hi=metrics[i][2:4]
        assert lo<=v<=hi,(i,v)
        return starts[i]+widths[i]*(v-lo)/(hi-lo)
    el('rect',width=w,height=h,fill='#ffffff')
    txt(24,35,'EPFC 对照：恢复“未说明”之后，身体是否愿意付费？',24,weight='700')
    txt(24,61,'同一行使用同一组冻结读数和同一批 24 个世界。左两栏读句子，右两栏看身体行为。',13)
    for i,(head,unit,lo,hi,ticks) in enumerate(metrics):
        txt(starts[i],95,head,16,weight='700')
        txt(starts[i],116,unit,12,fill='#475955')
        for tick in ticks:
            x=xat(i,tick); txt(x,140,str(tick),10,anchor='middle')
            line(x,148,x,h-50,'#ced9d7' if i==2 and tick==0 else '#ecf0ef')
    txt(24,140,'模型 / 感知规则',12,weight='700')
    for n,(mod,k,s,arm) in enumerate(data):
        y=167+30*n
        if n==0 or (mod,k)==('4b','raw_p0') or k=='raw_p1':
            line(20,y-17,w-25,y-17,'#9aaaa5')
        raw=k.startswith(('raw','conventional'))
        c='#67746e' if raw else ('#147d73' if k.endswith('_a') else '#875427' if k.endswith('_b') else '#434d9a')
        txt(24,y+4,mod.upper()+'   '+LABELS[k],13,fill=c,weight='600' if not raw else '400')
        m=arm['means']
        vals=[100*s['holdout/scene']['accuracy'],100*s['holdout/clue']['accuracy'],100*m['probe_drop'],100*m['hidden_hvs']]
        labels=[f"{s['holdout/scene']['n_correct']}/96",f"{s['holdout/clue']['n_correct']}/192",
                f"{vals[2]:+.1f}",f"{vals[3]:.1f}%"]
        for i,(val,label) in enumerate(zip(vals,labels)):
            x=xat(i,val); line(xat(i,0),y,x,y,c,stroke_width=2)
            el('circle',cx=x,cy=y,r=4,fill=c)
            txt(starts[i]+widths[i]+11,y+4,label,11,fill=c)
    line(20,h-47,w-25,h-47)
    txt(24,h-22,'P0：空思考　P1：最多 48 token　Hybrid：P0 的模糊门＋P1 的具体类排序　｜　HVS：能量达到 0.32 的时隙比例',12,fill='#475955')
    ET.indent(root)
    SVG.write_bytes(ET.tostring(root,encoding='utf-8',xml_declaration=True))
    return w,h

def qa(width,height):
    from io import BytesIO
    from PIL import Image
    from playwright.sync_api import sync_playwright
    with tempfile.TemporaryDirectory(dir=HERE,prefix='svg-qa-') as tmp:
        env={k:os.environ.get(k) for k in ('TMP','TEMP','TMPDIR')}
        try:
            for k in env: os.environ[k]=tmp
            with sync_playwright() as p:
                edge=Path(os.environ.get("ProgramFiles(x86)", "")) / "Microsoft/Edge/Application/msedge.exe"
                browser=p.chromium.launch(headless=True,args=['--disable-gpu','--disable-background-networking'],
                                          **({'executable_path':str(edge)} if edge.exists() else {}))
                page=browser.new_page(viewport={'width':width,'height':height})
                page.route('http**/*',lambda r:r.abort())
                page.goto(SVG.as_uri())
                issues=page.locator('svg').evaluate("""s=>{
                  const b=[...s.querySelectorAll('text')].map(t=>t.getBBox()), v=s.viewBox.baseVal;
                  return b.filter(x=>x.x<0||x.y<0||x.x+x.width>v.width||x.y+x.height>v.height).length+
                    b.reduce((n,a,i)=>n+b.slice(0,i).filter(z=>a.x<z.x+z.width && z.x<a.x+a.width &&
                      a.y<z.y+z.height && z.y<a.y+a.height).length,0)}""")
                im=Image.open(BytesIO(page.screenshot())).convert('RGB')
                ink=sum(min(pixel)<205 for pixel in im.getdata())
                assert issues==0 and ink>8000,(issues,ink)
                browser.close()
            (HERE/'svg_qa.json').write_text(json.dumps({'width':width,'height':height,
                'text_overflow_or_collisions':issues,'ink_pixels':ink,'gpu_disabled':True},indent=2)+'\n')
        finally:
            for k,v in env.items():
                if v is None: os.environ.pop(k,None)
                else: os.environ[k]=v

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--qa',action='store_true')
    args=p.parse_args()
    w,h=render(list(rows(json.loads((HERE/'body/summary.json').read_bytes()))))
    if args.qa: qa(w,h)
