"""Build the scale report and static SVGs from verified measurements, without a model."""
import hashlib
from html import escape
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET


ROOT=Path(__file__).resolve().parent
S1=ROOT/"results_stage1"
S2=ROOT/"results_stage2"
HW=ROOT.parent/"r4_2b4b_hw"/"results"
SCALES=("135m","2b","4b")
LAB={"135m":"135M","2b":"2B","4b":"4B"}
NAMES={"lm_no_body":"无身体","lm_fusion":"末层融合","lm_text":"等信息文本","m1_early":"M1 四槽前缀",
       "thought_zero":"零生成","thought_short":"12 token","body_only":"仅身体","bow_body":"词袋＋身体"}
FAMILY={"negation":"否定范围","contrast":"转折与生效条款","agent_patient":"给予者和接收者","utility_swap":"收益和代价互换"}
STYLES=("lm_no_body","lm_fusion","m1_early","lm_text")


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def table(cols,rows):
    return "\n".join("| "+" | ".join(map(str,x))+" |" for x in [cols,["---"]*len(cols),*rows])


def hardware():
    solo=read(HW/"audit_solo.json")
    assert solo["verified"]
    cache=read(HW/"cache_window.json")
    joint=read(HW/"coexist_audit.json")["paired"]
    records={}
    for s in SCALES[1:]:
        h=records[s]={}
        for ctx in (512,2048):
            rows=[r for r in solo["cross_pass"] if r["model"]==s and r["ctx"]==ctx]
            for field in ("ttft","tpot"):
                h[f"{field}_{ctx}"]=max(x for r in rows for x in r[f"{field}_p95_ms"] if x is not None)
        h["cached"]=max(cache[s]["cached_ttft_p95_ms"])
        h["cached_tpot"]=max(cache[s]["cached_tpot_p95_ms"])
        rows=[joint[f"joint_{s}_{hz}"] for hz in (5,24)]
        h["free"]=min(x for r in rows for x in r["min_free_mib"])
        h["peak"]=8192-h["free"]
        h["miss"]=[fn(x for r in rows for x in r["wall_miss_fraction"]) for fn in (min,max)]
        h["served"]=(sum(sum(r["accepted"]) for r in rows),sum(sum(r["requests"]) for r in rows))
    return records


def pct(v):
    return f"{v*100:.2f}%"


def pp(v):
    return f"{v*100:+.2f}"


def ci(d, *, hvs=False):
    f=(lambda x:f"{x:+.4f}") if hvs else pp
    return f"{f(d['mean'])} [{f(d['lo'])}, {f(d['hi'])}]"


def pval(d):
    return f"{d['p']:.4f}" if d["p"]<.01 else f"{d['p']:.3f}"


def ratio(a,n,k):
    return f"{a[n]}/{a[k]}" if a[k] else "不适用"


def exact(a):
    return ratio(a,"pair_exact","pairs")


def pe(a):
    return a["pair_exact"]/a["pairs"]


def contrast(tr,a,b):
    return tr[f"{a}_minus_{b}"]


def signed_contrast(tr,a,b,metric):
    v=tr.get(f"{a}_minus_{b}",{}).get(metric)
    if v is not None:
        return v
    v=tr.get(f"{b}_minus_{a}",{}).get(metric)
    return v|dict(mean=-v["mean"],lo=-v["hi"],hi=-v["lo"]) if v else None


COLORS=("#006b67","#934a12","#543799","#354d6d")
INK="#172f37"
GRAY="#4c626b"


class Svg:
    def __init__(self,w,h,title,desc):
        self.width=w
        self.height=h
        self.l=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-labelledby="title desc">',
                f'<title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc>',
                f'<rect width="{w}" height="{h}" fill="white"/>',
                '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">']

    def txt(self,x,y,s,sz=15,color=INK,weight=400,anchor="start"):
        self.l.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{sz}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(s))}</text>')

    def line(self,x1,y1,x2,y2,col="#c2ccd0",width=1,dash=None):
        dashed=f' stroke-dasharray="{dash}"' if dash else ""
        self.l.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{col}" stroke-width="{width}"{dashed}/>')

    def marker(self,x,y,k,col,size=5):
        if k==1:
            self.l.append(f'<rect x="{x-size:.2f}" y="{y-size:.2f}" width="{2*size}" height="{2*size}" fill="none" stroke="{col}" stroke-width="2.2"/>')
        elif k==2:
            self.l.append(f'<path d="M{x:.2f},{y-size-1:.2f} l{size+1},{size+1} l-{size+1},{size+1} l-{size+1},-{size+1} Z" fill="none" stroke="{col}" stroke-width="2.2"/>')
        elif k==3:
            self.l.append(f'<path d="M{x:.2f},{y-size-2:.2f} l{size+2},{2*size+3} h-{2*size+4} Z" fill="none" stroke="{col}" stroke-width="2.0"/>')
        else:
            self.l.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{size}" fill="{col}" stroke="white" stroke-width="1.5"/>')

    def save(self,p):
        s="\n".join(self.l+["</g></svg>"])+"\n"
        self.verify(s)
        p.write_text(s,encoding="utf-8")

    def verify(self,s):
        node=ET.fromstring(s)
        font_dir=Path(os.environ.get("WINDIR", "")) / "Fonts"
        if not (font_dir/"msyh.ttc").exists():
            return
        from PIL import ImageFont
        fonts={}
        boxes=[]
        for el in node.findall(".//{*}text"):
            size=int(el.attrib["font-size"])
            bold=int(el.attrib["font-weight"])>550
            key=size,bold
            if key not in fonts:
                fonts[key]=ImageFont.truetype(str(font_dir/("msyhbd.ttc" if bold else "msyh.ttc")),size)
            anchor={"start":"ls","middle":"ms","end":"rs"}[el.attrib["text-anchor"]]
            x,y=float(el.attrib["x"]),float(el.attrib["y"])
            a,b,c,d=fonts[key].getbbox(el.text,anchor=anchor)
            box=(a+x,b+y,c+x,d+y)
            if not (0<=box[0]<box[2]<=self.width and 0<=box[1]<box[3]<=self.height):
                raise ValueError(f"SVG text outside frame: {el.text}")
            for prev,name in boxes:
                if min(box[2],prev[2])-max(box[0],prev[0])>1 and min(box[3],prev[3])-max(box[1],prev[1])>1:
                    raise ValueError(f"Overlapping SVG labels: {name} / {el.text}")
            boxes.append((box,el.text))


def curves(scores):
    g=Svg(1060,665,"四项认知随规模的变化","所有点来自同一留出试次，四个面板从零起算。")
    g.txt(28,43,"认知随模型规模的变化",29,weight=700)
    g.txt(28,72,"同一留出集；135M 为 CPU FP32 锚点，2B / 4B 为 GPU Q4_K_M。各面板的标记对应下方图例。",16,GRAY)
    panels=[
        ("T1  夜间庇护","HVS",("lm_fusion","lm_no_body","m1_early","lm_text")),
        ("T2  句法反转","整对正确率",("lm_no_body",)),
        ("T3  四维身体","BA",("lm_fusion","lm_no_body","m1_early","lm_text")),
        ("T4  两段路费","BA",("thought_short","thought_zero")),
    ]
    for i,(name,unit,keys) in enumerate(panels):
        t=f"T{i+1}"
        x=26+(i%2)*522
        y=111+(i//2)*265
        g.txt(x,y,name,21,weight=700)
        g.txt(x,y+23,unit,13,GRAY)
        lx,rx=x+45,x+474
        top,bot=y+37,y+174
        for v in (0,.5,1):
            yy=bot-(bot-top)*v
            g.line(lx,yy,rx,yy,"#d2dce0",1)
            g.txt(lx-6,yy+5,(f"{v:.1f}" if i==0 else f"{v:.0%}"),12,GRAY,anchor="end")
        xx=[lx+31,(lx+rx)/2,rx-31]
        for j,sc in enumerate(SCALES):
            g.txt(xx[j],bot+21,LAB[sc],14,GRAY,anchor="middle")
        for pos,arm in enumerate(keys):
            k={"lm_fusion":0,"lm_text":1,"m1_early":2,"lm_no_body":3,"thought_short":0,"thought_zero":3}[arm]
            col=COLORS[k]
            coords=[]
            for xxj,sc in zip(xx,SCALES):
                a=scores[sc][t].get(arm)
                if a is not None:
                    value=a["utility"] if i==0 else pe(a) if i==1 else a["ba"]
                    coords.append((xxj,bot-(bot-top)*value))
            for u,v in zip(coords,coords[1:]):
                g.line(*u,*v,col,2.7,("6 3" if k==1 else "2 3" if k==2 else "8 3 2 3" if k==3 else None))
            for xv,yv in coords:
                g.marker(xv,yv,k,col,5 if k!=1 else 4)
            if t=="T2":
                for (xv,yv),sc in zip(coords,SCALES):
                    g.txt(xv,yv-10 if yv>top+18 else yv+19,exact(scores[sc][t][arm]),13,col,700,"middle")
            px=lx+pos*(105 if len(keys)==4 else 135)
            g.line(px,bot+46,px+23,bot+46,col,2.5)
            g.marker(px+11,bot+46,k,col,4)
            g.txt(px+29,bot+50,("M1 前缀" if arm=="m1_early" else "文本身体" if arm=="lm_text" else NAMES[arm]),13,GRAY)
    g.txt(28,648,"HVS：八个时段中安全的比例。BA：两类题答对率的平均值。M1 只在两档 Qwen 上测量。",14,GRAY)
    g.save(S2/"cognition_scaling.svg")


def pareto(scores,hw):
    g=Svg(1060,450,"2B 和 4B 的硬件成本与句法收益","左图横轴是历史重算首词延迟，右图是同卡身体与语言模型的整卡峰值；纵轴均为 T2 整对正确率。")
    g.txt(28,43,"为句法收益付出的硬件成本",29,weight=700)
    g.txt(28,73,"纵轴只用预注册的 T2 整对正确率，不把四种认知指标加权；同一高度比较横向成本。",16,GRAY)
    for j,(title,field,xmax,xticks,unit) in enumerate([
        ("历史重算首词延迟","ttft_2048",250,[0,50,100,150,200,250],"ms"),
        ("与 GPU 身体同卡的整卡占用峰值","peak",6900,[0,1500,3000,4500,6000],"MiB"),
    ]):
        x=30+j*523
        g.txt(x,117,title,19,weight=700)
        x0,x1=x+55,x+475
        y0,y1=310,150
        for v in (0,.25,.5,.75,1):
            yy=y0+(y1-y0)*v
            g.txt(x0-6,yy+4,f"{v:.0%}",12,GRAY,anchor="end")
            g.line(x0,yy,x1,yy,"#d2dce0",1)
        for v in xticks:
            xx=x0+(x1-x0)*v/xmax
            g.txt(xx,y0+21,v,12,GRAY,anchor="middle")
            g.line(xx,y0,xx,y0+5)
        g.txt(x1,y0+45,unit,14,GRAY,anchor="end")
        if field=="ttft_2048":
            xx=x0+(x1-x0)*200/xmax
            g.line(xx,y1,xx,y0,"#807478",1.2,"4 4")
            g.txt(xx-5,y1-6,"200 ms 线",12,GRAY,anchor="end")
        for k,s in enumerate(SCALES[1:]):
            xx=x0+(x1-x0)*hw[s][field]/xmax
            value=pe(scores[s]["T2"]["lm_no_body"])
            yy=y0+(y1-y0)*value
            col=[COLORS[0],COLORS[2]][k]
            dy=18 if yy < y1+25 else -12
            g.marker(xx,yy,k,col,size=7)
            g.txt(xx+(-10 if k==0 else 7),yy+dy,f"{LAB[s]} · {value:.1%}",13,col,700,"end" if k==0 else "start")
    g.txt(28,393,"延迟：4A 的 ctx=2048，每窗重读 512 槽历史再加 5 槽，取两轮较慢 p95。",14,GRAY)
    g.txt(28,421,"显存：4A 的 100K/8M GPU 身体场景，含桌面与驱动，取两轮两档负载中的最高采样值。",14,GRAY)
    g.save(S2/"hardware_pareto.svg")


def scale_tables(data):
    scores=data["scores"]
    sc=data["scaling"]
    outcomes=(("T1","lm_fusion","utility","融合 HVS"),("T2","lm_no_body","pair_exact","整对正确率"),
              ("T3","lm_fusion","ba","融合 BA"),("T4","thought_short","ba","12-token BA"))
    rows=[]
    for task,arm,metric,label in outcomes:
        vals=[scores[s][task][arm] for s in SCALES]
        vals=[(f"{v['utility']:.4f}" if metric=="utility" else f"{exact(v)} · {pct(pe(v))}" if metric=="pair_exact" else pct(v["ba"])) for v in vals]
        diffs=[sc[k][task][arm][metric] for k in ("135m_to_2b","2b_to_4b")]
        rows.append([task+" "+label,*vals,*[ci(x,hvs=metric=="utility")+"; p="+pval(x) for x in diffs]])
    return table(["留出指标","135M","2B","4B","2B 减 135M：差 [95% CI]；p","4B 减 2B：差 [95% CI]；p"],rows)


def body_results(data):
    scores,contrasts,sub=data["scores"],data["contrasts"],data["collision"]
    rows1,rows3,collision=[],[],[]
    for s in SCALES:
        for arm in STYLES:
            if arm not in scores[s]["T1"]:
                continue
            a=scores[s]["T1"][arm]
            delta=a["utility"]-scores[s]["T1"]["lm_no_body"]["utility"]
            d=contrasts[s]["T1"].get(arm+"_minus_lm_no_body",{}).get("utility")
            rows1.append([LAB[s],NAMES[arm],pct(a["ba"]),f"{a['utility']:.4f}",exact(a),
                          ratio(a,"should_correct_flip","should"),ratio(a,"false_flip","invariant"),
                          (ci(d,hvs=True)+"; "+pval(d)) if d else f"{delta:+.4f}" if arm!="lm_no_body" else "参照",
                          (lambda d:f"{d['mean']:.1%} [{d['lo']:.1%}, {d['hi']:.1%}]")(data["headroom"][s][arm])
                          if arm!="lm_no_body" else "参照"])
            a=scores[s]["T3"][arm]
            d=signed_contrast(contrasts[s]["T3"],arm,"lm_text","ba")
            extra=a["kv_mean"]-scores[s]["T3"]["lm_no_body"]["kv_mean"]
            rows3.append([LAB[s],NAMES[arm],pct(a["ba"]),f"{a['utility']:.4f}",exact(a),
                          ratio(a,"should_correct_flip","should"),ratio(a,"false_flip","invariant"),
                          f"{extra:+.2f}",(ci(d)+"; "+pval(d)) if d else ("参照" if arm=="lm_text" else "见逐项结果")])
            ca=sub[s]["scores"][arm]
            d=signed_contrast(sub[s]["contrasts"],arm,"lm_text","ba")
            cpe=signed_contrast(sub[s]["contrasts"],arm,"lm_text","pair_exact")
            collision.append([LAB[s],NAMES[arm],pct(ca["ba"]),exact(ca),
                              (ci(d)+"; "+pval(d)) if d else ("参照" if arm=="lm_text" else "见逐项结果"),
                              ci(cpe)+"; "+pval(cpe) if cpe else ("参照" if arm=="lm_text" else "见逐项结果")])
    return (
        table(["模型","身体接口","BA","HVS","整对","应翻方向对","不应翻误翻","减无身体 HVS [CI]；p","差 / 先知差 [CI]"],rows1),
        table(["模型","身体接口","BA","HVS","整对","应翻方向对","不应翻误翻","额外 KV 槽","BA 减文本 [CI]；p"],rows3),
        table(["模型","身体接口","单次 BA","整对","BA 减文本 [CI]；p","整对率减文本 [CI]；p"],collision),
    )


def syntax(data):
    scores,families=data["scores"],data["families"]
    rows=[]
    for key,name in FAMILY.items():
        a=[families[s][key]["lm_no_body"] for s in SCALES]
        ds=[data["family_scaling"][x][key]["pair_exact"] for x in ("135m_to_2b","2b_to_4b")]
        rows.append([name,*[pct(m["ba"])+" · "+exact(m) for m in a],*[ci(d)+"; "+pval(d) for d in ds]])
    a=[scores[s]["T2"]["lm_no_body"] for s in SCALES]
    ds=[data["scaling"][x]["T2"]["lm_no_body"]["pair_exact"] for x in ("135m_to_2b","2b_to_4b")]
    rows.append(["全部",*[pct(m["ba"])+" · "+exact(m) for m in a],*[ci(d)+"; "+pval(d) for d in ds]])
    return table(["T2 类别","135M：BA · 整对","2B：BA · 整对","4B：BA · 整对",
                  "2B 减 135M 整对率 [CI]；p","4B 减 2B 整对率 [CI]；p"],rows)


def controls(data):
    scores=data["scores"]
    t4=[]
    for arm in ("body_only","bow_body","lm_no_body","lm_fusion","lm_text"):
        vals=[scores[s]["T4"][arm] for s in SCALES]
        t4.append([NAMES[arm],*[pct(v["ba"])+" · "+exact(v) for v in vals]])
    ctl=[]
    for arm,name in (("oracle_full","全信息先知"),("oracle_no_body","无身体先知"),
                     ("oracle_no_language","无语言先知"),("body_only","仅身体小头"),("bow_body","词袋＋字符＋身体")):
        vals=[scores["135m"][t][arm] for t in ("T1","T2","T3","T4")]
        ctl.append([name,f"{vals[0]['utility']:.4f}",pct(vals[1]["ba"])+" · "+exact(vals[1]),
                    pct(vals[2]["ba"]),pct(vals[3]["ba"])])
    return [
        table(["三档共用参照","T1 HVS","T2 BA · 整对","T3 BA","T4 BA"],ctl),
        table(["T4 单独拟合的常规臂","135M：BA · 整对","2B：BA · 整对","4B：BA · 整对"],t4),
    ]


def thought(data):
    scores,ds,contrasts=data["scores"],data["drafts"],data["contrasts"]
    primary,extra,examples=[],[],[]
    for s in SCALES:
        labs=("thought_zero","thought_short")
        a,b=[scores[s]["T4"][arm] for arm in labs]
        c=contrast(contrasts[s]["T4"],*reversed(labs))["ba"]
        draft=ds[s]["thought_short"]
        primary.append([LAB[s],pct(a["ba"]),pct(b["ba"]),exact(a)+" · "+exact(b),ci(c),pval(c),
                        f"{draft['mean_tokens']:.1f}",f"{draft['correct_four_fields']}/{draft['n']}"])
        for mode in ("locked","check") if s!="135m" else ():
            prefix=f"explore_{mode}_"
            a,b,c=[scores[s]["T4"][prefix+str(n)] for n in (0,12,32)]
            c0=contrast(contrasts[s]["T4"],prefix+"32",prefix+"0")["ba"]
            c12=contrast(contrasts[s]["T4"],prefix+"32",prefix+"12")["ba"]
            d=ds[s][prefix+"32"]
            extra.append([LAB[s],("原题尾" if mode=="locked" else "Check:"),
                          pct(a["ba"]),pct(b["ba"]),pct(c["ba"]),ci(c0)+"; "+pval(c0),ci(c12)+"; "+pval(c12),
                          f"{d['mean_tokens']:.1f}",f"{d['correct_four_fields']}/{d['n']}"])
        for arm,desc in ([("thought_short","主榜 12")] if s=="135m" else
                         [("thought_short","主榜 12"),("explore_check_32","Check: 32")]):
            d=ds[s][arm]
            ex=d["examples"][0]
            scratch=json.dumps(ex["thought"],ensure_ascii=False).replace(chr(96),"&#96;")
            examples.append(f"- {LAB[s]} / {desc}，正确动作{('拒绝','接受')[ex['label']]}、模型动作{('拒绝','接受')[ex['action']]}："
                            +chr(96)+scratch+chr(96)+"。")
    return (table(["模型","零 BA","12 BA","整对：零 · 短","短减零 BA [CI]","p","平均生成 token","完整账本"],primary),
            table(["模型","题尾","零 BA","12 BA","32 BA","32 减零 [CI]；p","32 减 12 [CI]；p","平均 token（32）","完整账本（32）"],extra),
            "\n".join(examples))


def cue_results(data):
    rows=[]
    for s in SCALES[1:]:
        ds=[contrast(data["contrasts"][s]["T4"],f"explore_check_{n}",f"explore_locked_{n}")["ba"]
            for n in (0,12,32)]
        rows.append([LAB[s],*[ci(d)+"; "+pval(d) for d in ds]])
    return table(["只换题尾：Check: 减原题尾","0 token 的 BA 差 [CI]；p","12 token","32 token"],rows)


def diagnose(data):
    raw=data["forced_diagnostic"]
    rows=[]
    counts=[]
    for sc in SCALES[1:]:
        for t in ("T2","T4"):
            f=raw[sc][t]
            s=f["scores"]
            ref=f["reference"]
            train=data["training_scores"][sc][t][ref]
            test=data["scores"][sc][t][ref]
            d=f["contrast"]
            rows.append([LAB[sc]+" "+t,pct(train["ba"])+" · "+exact(train),pct(test["ba"])+" · "+exact(test),
                         pct(s["ba"])+" · "+exact(s),ci(d["ba"])+"; "+pval(d["ba"]),
                         ci(d["pair_exact"])+"; "+pval(d["pair_exact"])])
        forced4=read(S2/sc/"forced"/"T4_test_trials.json")["rows"]
        counts.append(f"{LAB[sc]} 接受 {sum(r['arms']['forced_yesno']['action'] for r in forced4)}/{len(forced4)}")
    return [
        "单列无头诊断：看过 2B 主榜后固定协议，两档模型都问一对相反的英语问题，比较 Yes/No 的 logit 双差。"
        "不训练头、不生成草稿、不用聊天模板，但问法和打分同时改变；每条用两次前向。与主榜对比仅用于判别本模型对接口是否敏感。",
        table(["规模 / 任务","原头训练：BA · 整对","原头测试：BA · 整对","无头测试：BA · 整对","无头减原头 BA [CI]；p","整对率差 [CI]；p"],rows),
        "T2 上两档小头的训练整对均为 96/96，丢分发生在未见句式与实体。"
        f"换成无头问答后，2B 从 {exact(data['scores']['2b']['T2']['lm_no_body'])} 变为 {exact(raw['2b']['T2']['scores'])}，"
        f"4B 从 {exact(data['scores']['4b']['T2']['lm_no_body'])} 变为 {exact(raw['4b']['T2']['scores'])}，两档的点估计排序翻转。"
        "这直接说明规模优势依赖题尾与读出组合，不能把主榜解释为模型在任意接口下的上限。",
        "T4 无头诊断的动作分布："+"、".join(counts)+"。两档均退化为恒定动作，50% 不是两段路费已经算对一半的证据。",
        "下一步在同一个 4B、同一留出集上，固定问法比较末层、其他层与 Yes/No 评分，再固定评分比较裸续写和原生模板。"
        "只有这些控制后仍存在稳定缺口，才值得上 L4 测 7B/9B；现有证据没有单独识别模板、读出层和规模的因果贡献。",
    ]


def anchor_table():
    root=S2/"anchor135_gpu"
    info=read(root/"comparison.json")
    verify=read(root/"verification.json")
    if not verify["passed"] or verify["comparison_sha256"]!=digest(root/"comparison.json"):
        raise ValueError("135M GPU anchor comparison seal mismatch")
    times=read(root/"timings.json")
    rows=[]
    for t,arm in (("T1","lm_fusion"),("T2","lm_no_body"),("T3","lm_fusion"),("T4","thought_zero"),("T4","thought_short")):
        m=info["tasks"][t][arm]
        def display(k):
            v=m[k]
            return f"{v['hvs']:.4f}" if t=="T1" else exact(v) if t=="T2" else pct(v["ba"])
        rows.append([t+" "+NAMES[arm],display("stage1_cpu"),display("gpu_using_stage1_head"),display("gpu_refit"),
                     f"{m['old_head_actions_matching']}/{m['n']}",f"{m['refit_actions_matching']}/{m['n']}"])
    return [
        "### 135M 的真实 GPU 对照",
        f"CPU 锁榜值仍作为逐级门槛的基准。另用原 135M 权重转出的 F32 GGUF 和原分词器在同卡完整前向，FP16 KV；"
        f"主榜 {times['primary_seconds']:.1f} 秒，重放并套原 CPU 头 {times['replay_and_reference_seconds']:.1f} 秒。"
        "原头套 GPU 特征隔离后端数值变化；GPU 重拟合还包含训练头对这些变化的响应。动作一致数都按原 CPU 逐条对照。",
        table(["指标","原 CPU","GPU 特征＋原头","GPU 重拟合","原头动作一致","重拟合动作一致"],rows),
    ]


def observation(data):
    s,c,sub=data["scores"],data["contrasts"],data["collision"]
    a=s["4b"]["T1"]["m1_early"]
    d=contrast(c["4b"]["T1"],"m1_early","lm_no_body")["utility"]
    h=data["headroom"]["4b"]["m1_early"]
    no=s["4b"]["T1"]["lm_no_body"]
    ac=s["4b"]["T1"]["lm_text"]
    actual=s["2b"]["T1"]["m1_early"]["utility"]
    ceiling=s["4b"]["T1"]["oracle_no_body"]["utility"]
    t1=(f"4B 的 M1 相对无身体 HVS {d['mean']:+.4f}，点估计为理论差的 {h['mean']:.1%}，"
        f"区间为 {h['lo']:.1%} 至 {h['hi']:.1%}，没有建立“真能拿到一半以上”的结论；"
        f"但方向正确的应翻对仅 {ratio(a,'should_correct_flip','should')}，误翻 {ratio(a,'false_flip','invariant')}。"
        f"绝对 HVS 为 {a['utility']:.4f}，还低于 2B M1 的 {actual:.4f}。4B 文本相对无身体为 {ac['utility']-no['utility']:+.4f}，"
        f"高于先知差是因为比较的起点较低（4B 无身体 {no['utility']:.4f}，无身体先知 {ceiling:.4f}），并没有超过全信息先知。"
        "平均回报改善，不等于识别出了哪些机会应该随身体翻转。")
    f=data["families"]["4b"]
    t2=("4B 的正确整对来自"+"、".join(FAMILY[k]+" "+exact(f[k]["lm_no_body"]) for k in FAMILY if f[k]["lm_no_body"]["pair_exact"])+
        "；"+"、".join(FAMILY[k] for k in FAMILY if not f[k]["lm_no_body"]["pair_exact"])+"仍未整对答对。T2 过线发生在特定关系上，不是四种句法都跃升。")
    delta=contrast(c["4b"]["T3"],"m1_early","lm_text")["ba"]
    cx=contrast(sub["4b"]["contrasts"],"m1_early","lm_text")["ba"]
    kv=s["4b"]["T3"]["lm_text"]["kv_mean"]-s["4b"]["T3"]["m1_early"]["kv_mean"]
    t3=(f"4B M1 比文本省 {kv:.0f} 个槽。在全部 384 行上，BA 差 {ci(delta)} 个百分点，"
        f"bootstrap 下界略高于零，而双侧按块置换 p={pval(delta)}。在真正无法用四个阈值位区分的 54 对上，"
        f"同一差值为 {ci(cx)} 个百分点（p={pval(cx)}），不能判定连续接口显著优于文本或与之等效。")
    return t1,t2,t3


def matrix(scores,hw,times):
    rows=[]
    for s in SCALES:
        a=scores[s]
        h=hw.get(s)
        rows.append([LAB[s],f"{a['T1']['lm_fusion']['utility']:.4f}",exact(a["T2"]["lm_no_body"]),
                     pct(a["T3"]["lm_fusion"]["ba"]),pct(a["T4"]["thought_short"]["ba"]),
                     (f"{h['ttft_512']:.1f} / {h['ttft_2048']:.1f} / {h['cached']:.1f}" if h else "4A 未测"),
                     (f"{h['tpot_512']:.1f} / {h['tpot_2048']:.1f}" if h else "4A 未测"),
                     (f"{h['peak']:.0f} / {h['free']:.0f}" if h else "4A 未测"),
                     f"{times[s]['primary_seconds']:.1f}"])
    return table(["模型","T1 融合 HVS","T2 整对","T3 融合 BA","T4 短 BA","TTFT p95：短 / 重算 / 缓存 (ms)",
                  "TPOT p95：短 / 重算 (ms)","同卡峰 / 空闲 (MiB)","本次 GPU 主榜墙钟 (s)"],rows)


def verdict(d):
    sc=d["scaling"]
    t2=[sc[k]["T2"]["lm_no_body"]["pair_exact"] for k in ("135m_to_2b","2b_to_4b")]
    passed=[v["mean"]>=.10 and v["lo"]>0 for v in t2]
    t4=[contrast(d["contrasts"][s]["T4"],"thought_short","thought_zero")["ba"] for s in SCALES]
    fired=[LAB[s] for s,v in zip(SCALES,t4) if v["lo"]>0]
    phase="；".join(x+(" 过线" if ok else " 未过线")+"（"+ci(v)+" 个百分点）"
                     for x,ok,v in zip(["135M 到 2B","2B 到 4B"],passed,t2))
    why=("软实时默认选 2B；4B 只为明确需要的关系句法收益升级，优先使用已缓存历史。"
         "4B 过了句法跃升门，但距可靠处理整题仍远，不能把单项改善推广到身体控制或多步算账。"
         if passed[1] else "RTX 3070 上保留 2B 作为软实时默认：4B 更贵，且没有达到预先定义的逐级句法跃升。"
                           "是否升级，由各任务的配对收益决定。")
    thought_msg=("主榜的短生成收益门只在 "+"、".join(fired)+" 通过。" if fired else
                 "三档模型的主榜均未通过短生成收益门。")
    return why,phase,thought_msg


def timing_table(times):
    rows=[]
    for s in SCALES[1:]:
        t=times[s]
        rows.append([LAB[s],*[f"{t[k+'_seconds']:.1f}" for k in ("primary","extras","replay")],
                     f"{read(S2/s/'extras'/'full_gpu_replay.json')['seconds']:.1f}",
                     f"{sum(t[k+'_including_prechecks_load_close_seconds'] for k in ('primary','extras','replay')):.1f}",
                     " / ".join(f"{t[k+'_load_seconds']:.2f}" for k in ("primary","extras","replay"))])
    return table(["模型","主榜 (s)","扩展 (s)","主榜复跑＋扩展抽验 (s)","扩展另行全量重放 (s)","前三阶段含核验与载卸 (s)","前三次启动桥并载入 (s)"],rows)


def report():
    data=read(S2/"analysis.json")
    scores=data["scores"]
    verify=read(S2/"verification.json")
    if not verify.get("passed",verify.get("pass",False)):
        raise ValueError("Independent verification must pass before reporting")
    gate=read(S2/"bridge_gate"/"verification.json")
    assert all(gate[s]["pass"] for s in SCALES[1:])
    hw=hardware()
    times={s:read(S2/s/"timings.json") for s in SCALES[1:]}
    times["135m"]=read(S2/"anchor135_gpu"/"timings.json")
    parts1,parts3,parts54=body_results(data)
    cal,standard_t4=controls(data)
    t4a,t4b,examples=thought(data)
    length_effect=contrast(data["contrasts"]["4b"]["T4"],"explore_locked_32","explore_locked_12")["ba"]
    top,phase,short=verdict(data)
    obs1,obs2,obs3=observation(data)
    delta=hw["4b"]["peak"]-hw["2b"]["peak"]
    draft_text=[]
    for s in SCALES[1:]:
        t=data["drafts"][s]["thought_short"]
        draft_text.append(f"{LAB[s]} 有数字 {t['numeric_text']}/{t['n']}、提到路线 {t['mentions_route']}/{t['n']}、"
                          f"提到算术 {t['mentions_arithmetic']}/{t['n']}")
    full=read(ROOT/"benchmark_locked"/"oracle_gate.json")
    safe=full["tasks"]["T1"]["full_advantage"]["no_body"]
    head_counts=[read((S1 if s=="135m" else S2/s)/"T2_complete.json")["summary"]["head_parameters"]["lm_no_body"] for s in SCALES]
    sections=[
        "# Round 4B｜扩大冻结模型，哪些生存判断真的改善？",
        f"**选型裁决：{top}**",
        f"预注册的 T2 句法门要求，相邻规模整对正确率至少提高 10 个百分点，且配对 95% 区间下界大于零。{phase}。{short}",
        "## 相邻规模的实际变化",
        "704 条训练、896 条留出试次沿用 Stage 1 的数据锁。135M 主榜使用已核验的 CPU FP32 锚点；2B 指 Qwen3-1.7B，"
        "4B 指 Qwen3-4B，均为 Q4_K_M、真实 RTX 3070 Laptop 8 GiB 全层卸载。四项分别计分。",
        scale_tables(data),
        *anchor_table(),
        "改用同卡 GPU 重拟合的 135M 为起点，T2 的 2B 减 135M 整对率差为 "
        +ci(data["gpu_anchor_sensitivity"]["gpu135_to_2b"]["T2"]["lm_no_body"]["pair_exact"])
        +" 个百分点；"+("达到" if data["gpu_anchor_sensitivity"]["t2_gpu135_to_2b_gate"] else "未达到")+"相同门槛。",
        "百分比指标的差值单位为百分点；HVS 保留原单位。BA 是接受和拒绝两类各自正确率的平均。整对全对要求同一对的两个动作都正确。"
        "区间按同一世界/地点配对重采样 10,000 次，p 是双侧按块交换模型的随机化检验。各项 p 为未校正值；预注册的 T2 和 T4 判据按原协议判断，分组与新增臂单列解释。",
        "![四维认知随规模的变化](results_stage2/cognition_scaling.svg)",
        cal,
        "## T1｜有电和没电，动作该不该换",
        f"24 个世界，48 对该翻转、48 对应保持。HVS 是八个夜间时段中安全的比例，先知的身体优势为 {ci(safe,hvs=True)}。"
        "末列把同规模“身体臂减无身体”的 HVS 差除以该理论差；两个模型即使这个比例相同，其绝对 HVS 或误翻数也可能不同。",
        parts1,
        obs1,
        "## T2｜相同词袋能否读出相反的意思",
        syntax(data),
        obs2,
        "每类 16 对，总计 64 对。每对词频、字符 1–5 元组多重集与三款分词器各自的 token ID 多重集均相同。"
        "确定性词袋或平均词嵌入的整对上限为 0/64。区间衡量八个固定测试句式在这批地点上的变化。",
        "## T3｜四维状态换成文本是否更准",
        parts3,
        "额外槽数是相对同一模型无身体输入的逻辑 KV 位置；负号差值表示该连续接口比文本答对得少。"
        "末层融合不占新槽，M1 把四个动态槽放在题目之前，同原文嵌入一次前向。若区间跨零，只表示此次没有分出高低；没有预设等效界值，不能据此宣称等效。",
        f"**只看 54 对二值化后完全相同的身体。** 这 108 行来自原 24 个世界中的 {data['collision']['4b']['blocks']} 个；"
        "它们都是应翻对，同一对中四维状态按 0.50 分箱后完全相同，正确动作却相反。",
        parts54,
        obs3,
        "## T4｜多写几步是否真的算得更准",
        "**锁定主榜。** 相同的含身体提示与同一个读出头，读出位置是题尾或消费完最多 12 个实际生成 ID 的末位置。读出头的训练在两种位置等量取样。"
        "参考草稿只有四个字段：仪表是否一致、实际路线、两段总费、最终余量。下表的“完整账本”按开头四字段及数值全部正确计。",
        t4a,
        standard_t4,
        "**单列探索：题尾 × token 预算。** 用独立于主榜的一套读出头，在原题尾与简短 Check: 题尾、0/12/32 三种预算上等量训练，"
        "测试时共享同一组权重。短预算是同一次贪心序列的前缀；相同题尾可直接比较步数，不能把探索臂的最优成绩回填主榜。",
        t4b,
        cue_results(data),
        "在这两种固定题尾上，没有观察到把预算从 12 增至 32 就能稳定突破单步读出的现象；"
        f"4B 的原题尾从 12 增至 32 反而使 BA 变化 {ci(length_effect)} 个百分点（名义 p={pval(length_effect)}）。"
        "Check: 的同预算配对区间均跨零。不能用某组的单个最高分倒推出最少需要多少 token。",
        "锁定 12-token 草稿的表面形态："+ "；".join(draft_text)+"。提到数字或路线不等于算对；结合“完整账本”和动作得分判断。",
        "以下取同一份试次序列中按 ID 排序的第一个样本，保留原始续写及换行转义，样本选择与预测成败无关。\n\n"+examples,
    ]
    sections.extend([
        "## 帕累托选型",
        matrix(scores,hw,times),
        f"4B 同卡整卡峰值比 2B 约高 {delta:,.0f} MiB（{delta/1024:.2f} GiB）。短窗为 ctx=512；重算为 ctx=2048，每窗重读 512 槽历史再加 5 槽。"
        "缓存列只追加 5 槽；各格均取两轮中较慢 p95。221.0 ms 是首词重算时间，不是启动进程或载入模型时间。"
        "显存取 100K/8M GPU 身体同卡、两种放电负载与两轮中的最坏采样，含桌面与驱动。",
        "![硬件成本与预注册句法成绩](results_stage2/hardware_pareto.svg)",
        "同卡 1 ms 身体墙钟错期率："
        + "；".join(f"{LAB[s]} {pct(hw[s]['miss'][0])} 至 {pct(hw[s]['miss'][1])}" for s in SCALES[1:])
        +"。200 ms 的闭环请求按实际创建数按时写回 400/401，另 1 次是身体已结束。若硬约束是每个身体 tick 都不超 1 ms，两款均不应放在同卡截止路径。",
        timing_table(times),
        "以上三档主榜墙钟都来自本次真实 GPU，含特征抽取与 CPU 小头拟合。135M 的代表成绩沿用 CPU 锁榜，"
        "其 GPU 重拟合对照见前表。扩展计时含 M1 选基和 32-token 对照；复跑另计。",
        "## 如何定位下一步",
        "本实验锁定的是**无聊天模板的续写＋冻结末层读出**。两款 Qwen3 权重都是后训练的混合思考/非思考款，不是 Base 权重。"
        "135M 到 Qwen 还同时换了模型族、分词器和精度；两档 Qwen 是同家族、同量化、同 GPU 的发布模型比较，并未单独控制预训练与后训练过程。",
        *diagnose(data),
        "## 复核与证据",
        "两档 GPU 模型分别载入并释放。每题从空 KV 开始，不加聊天模板或系统指令；使用同形状单次物理预填充，"
        "生成时每步追加一个实际 ID。在单批五槽 token/embedding 路径上，两档最大 logits/隐态误差均为零；"
        "若改成 3+2 对一次 5 槽，最大 logits 差分别为 "+f"{gate['2b']['mixed_vs_token_max_abs']:.4f}、{gate['4b']['mixed_vs_token_max_abs']:.4f}。"
        "这也是主测不混用两种切分方式的原因。",
        "每个任务都先用训练标签拟合 48 宽小头并保存，再给留出题打分。小头架构相同，输入层随冻结隐态变宽："
        f"T2 无身体头按三档大小分别有 {head_counts[0]:,}、{head_counts[1]:,}、{head_counts[2]:,} 个可训练参数。M1 在训练世界内比较候选正交基，"
        "选定后用完整训练集拟合；测试时头不再额外看身体。四项主榜留出试次在 GPU 上复跑；"
        "T1/T3/T4 扩展另在每个规模重新前向全部 1,728 个留出读出端点，逐条核对隐态字节、槽数、草稿和 token ID，再独立重放小头。",
    ])
    files=[("数据与协议锁",ROOT/"benchmark_locked"/"manifest.json"),("135M 留出核验",S1/"verification.json"),
           ("GGUF 工件清单",ROOT.parent/"r4_shared"/"manifest.json"),("真实 GPU 验桥",S2/"bridge_gate"/"verification.json"),
           ("2B GPU 复跑",S2/"2b"/"gpu_replay.json"),("4B GPU 复跑",S2/"4b"/"gpu_replay.json"),
           ("135M GPU 锚点",S2/"anchor135_gpu"/"verification.json"),
           ("2B 扩展全量重放",S2/"2b"/"extras"/"full_gpu_replay.json"),("4B 扩展全量重放",S2/"4b"/"extras"/"full_gpu_replay.json"),
           ("完整成绩与配对差",S2/"analysis.json"),("Stage 2 独立核验",S2/"verification.json"),
           ("4A 短窗与长窗",HW/"audit_solo.json"),("4A 缓存历史",HW/"cache_window.json"),("4A 同卡水位与错期",HW/"coexist_audit.json")]
    import os
    sections.append(table(["证据","SHA-256"],[[f"[{n}]({Path(os.path.relpath(p,ROOT)).as_posix()})",chr(96)+digest(p)+chr(96)] for n,p in files]))
    sections.append("[整套交付清单](results_stage2/manifest.json) · [复算方法](results_stage2/METHODS.md) · "
                    "[2B 逐试次、头与特征](results_stage2/2b/) · [4B 逐试次、头与特征](results_stage2/4b/) · "
                    "[4A 硬件报告](../r4_2b4b_hw/REPORT_R4A_HW.md)")
    curves(scores)
    pareto(scores,hw)
    return "\n\n".join(sections)+"\n"


if __name__=="__main__":
    (ROOT/"REPORT_R4B_SCALING.md").write_text(report(),encoding="utf-8")
