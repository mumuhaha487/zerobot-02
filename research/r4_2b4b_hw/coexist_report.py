"""Render paired R4A hardware trials from raw-derived summaries."""

import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET


def load(run):
    if isinstance(run, dict):
        return run
    path = Path(run)
    if path.is_dir():
        path = path/"coexist.json"
    return json.loads(path.read_text(encoding="utf-8"))


def value(row, *keys):
    for key in keys:
        if row is None or key not in row:
            return None
        row = row[key]
    return row


def fmt(v, digits=2):
    return "·" if v is None else f"{v:.{digits}f}"


def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str,r)) + " |" for r in (headers,["---"]*len(headers),*rows))


def label(mode, model):
    return {"body":"SNN 独跑","joint":f"{model.upper()} + GPU 身体","llm":f"{model.upper()} 独跑",
            "cpu":f"{model.upper()} + CPU 身体"}.get(mode,"") if model else "SNN 独跑"


def picture(w, h, title):
    root = ET.Element("svg",{"xmlns":"http://www.w3.org/2000/svg","viewBox":f"0 0 {w} {h}",
                              "width":str(w),"height":str(h),"role":"img"})
    ET.SubElement(root,"title").text=title
    def elem(tag, **attrs):
        return ET.SubElement(root,tag,{k.replace("_","-"):str(v) for k,v in attrs.items()})
    def text(x,y,label,size=12,color="#273232",anchor="start",weight="normal"):
        e=elem("text",x=x,y=y,font_family="Arial, sans-serif",font_size=size,fill=color,
               text_anchor=anchor,font_weight=weight)
        e.text=str(label)
    elem("rect",x=0,y=0,width=w,height=h,fill="white")
    text(22,33,title,20,weight="bold")
    return root,elem,text


def tail_svg(out, rows):
    h=130+len(rows)*40
    root,elem,txt=picture(850,h,"SNN CUDA event latency | p95 to p99")
    txt(22,55,"Upper: primary   Lower: repeat   Filled marker: p99   Log scale (ms)")
    left,right,top,bottom=182,796,74,h-36
    nums=[z for _,pairs in rows for pair in pairs if pair for z in pair if z is not None and z>0]
    lo,hi=min(nums+[.1])*.77,max(nums+[1.])*1.3
    def x(t):
        return left+(right-left)*(math.log(t)-math.log(lo))/(math.log(hi)-math.log(lo))
    for k in range(math.floor(math.log10(lo)),math.ceil(math.log10(hi))+1):
        for mult in (1,2,5):
            tick=mult*10.**k
            if lo<=tick<=hi:
                xx=x(tick)
                elem("line",x1=xx,x2=xx,y1=top-6,y2=bottom,stroke="#b33f2b" if tick==1 else "#e1e4e4",
                     stroke_width=1.8 if tick==1 else 1)
                txt(xx,bottom+19,f"{tick:g}",anchor="middle")
    for i,(name,pairs) in enumerate(rows):
        yy=top+16+i*40
        txt(22,yy+4,name)
        for dy,pair,color in zip((-5,5),pairs,("#167768","#3e5597")):
            if not pair or None in pair:
                continue
            y=yy+dy
            a,b=map(x,pair)
            elem("line",x1=a,x2=b,y1=y,y2=y,stroke=color,stroke_width=2.5)
            elem("circle",cx=a,cy=y,r=3.6,stroke=color,fill="white",stroke_width=1.5)
            elem("circle",cx=b,cy=y,r=3.6,fill=color)
    ET.ElementTree(root).write(out,encoding="utf-8",xml_declaration=True)


def memory_svg(out, rows):
    h=126+len(rows)*42
    root,elem,txt=picture(850,h,"Minimum sampled free VRAM | whole GPU")
    txt(22,55,"Worst rate per condition   Upper: primary   Lower: repeat   Red line: 512 MiB reserve")
    left,right,top,bottom=174,760,74,h-34
    numbers=[z for _,pair in rows for z in pair if z is not None]
    limit=max(1024,math.ceil(max(numbers+[512])/1024)*1024)
    def x(v):
        return left+v/limit*(right-left)
    for tick in range(0,limit+1,max(1024,limit//4//1024*1024)):
        elem("line",x1=x(tick),x2=x(tick),y1=top-8,y2=bottom,stroke="#e1e4e4")
        txt(x(tick),bottom+20,str(tick),anchor="middle")
    for i,(name,pair) in enumerate(rows):
        yy=top+15+i*42
        txt(22,yy+5,name)
        for dy,val,color in zip((-6,6),pair,("#167768","#3e5597")):
            if val is None:
                continue
            y=yy+dy
            elem("rect",x=left,y=y-3,width=x(val)-left,height=6,fill=color)
            txt(x(val)+6,y+4,fmt(val,0),11,color)
    elem("line",x1=x(512),x2=x(512),y1=top-8,y2=bottom,stroke="#b33f2b",stroke_dasharray="4 3",stroke_width=1.8)
    ET.ElementTree(root).write(out,encoding="utf-8",xml_declaration=True)


def render(primary,replay,out:Path,crossover=None) -> str:
    p,r = load(primary),load(replay)
    ix = [{(z["mode"],z["model"],z["rate"]):z for z in d["trials"]} for d in (p,r)]
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    def duo(key):
        return [index.get(key) for index in ix]
    def pair(rows, key, digits=2, multiplier=1):
        vals=[value(z,*key) for z in rows]
        return " / ".join(fmt(None if v is None else v*multiplier,digits) for v in vals)
    def acceptance(z):
        return f"{z['accepted']}/{z['requests']}" if z else "·"
    def exists(key):
        return any(key in index for index in ix)
    def windows_summary(run_specs):
        accepted=nominal=extra=extra_end=all_ok=all_requests=0
        for source,default,d in run_specs:
            folder=Path(source) if not isinstance(source,dict) else out/default
            if folder.is_file():
                folder=folder.parent
            for z in d["trials"]:
                if z["mode"]!="joint":
                    continue
                path=folder/z["id"]/"jobs.json"
                if not path.is_file():
                    return None
                for j in json.loads(path.read_text(encoding="utf-8")):
                    ok=j["status"]=="accepted"
                    all_ok+=ok
                    all_requests+=1
                    if j["version"]*200<z["ticks"]:
                        nominal+=1
                        accepted+=ok
                    else:
                        extra+=1
                        extra_end+=j["status"]=="end_of_run"
        msg=f"名义 {d['ticks']/1000:.3f} 秒内启动的原定窗口按时 {accepted}/{nominal}。"
        if extra:
            msg+=(f"最后一 tick 超过名义终点，按 200 ms 墙钟节拍额外开启 {extra} 窗，其中 {extra_end} 窗因身体停止而未写回"
                  f"（end_of_run）；按实际创建请求计为 {all_ok}/{all_requests}。")
        return msg
    rates={5:"5.3",24:"24.2"}
    snn_rows,tail = [],[]
    for rate,hz in rates.items():
        for mode,model in (("body",None),("joint","2b"),("joint","4b")):
            key=mode,model,rate
            if not exists(key):
                continue
            rows=duo(key)
            ev=[value(z,"metrics","all","event_ms") for z in rows]
            e=[" / ".join(fmt(value(a,k),3) for k in ("p50","p95","p99","max")) for a in ev]
            snn_rows.append([hz,label(mode,model),*e,pair(rows,("metrics","all","over_1ms_fraction"),2,100),
                             pair(rows,("metrics","all","wall_miss_fraction"),2,100)])
            tail.append((f"{hz} Hz | "+(f"{model.upper()} joint" if model else "SNN alone"),
                         [None if not a else [a["p95"],a["p99"]] for a in ev]))
    sections=["## GPU 身体与模型同卡",
        f"每条件 {p['ticks']:,} 个 1 ms tick，一步不跳。SNN 为 100,000 个细胞、8,000,000 条边：CUDA 事件包围细胞、双迹事件及分片更新内核；首事件开始执行前的排队不计入 GPU 事件时间。墙钟错期按第 t 步实际结束晚于起点 + t ms 统计。表内两数依次为主测 / 独立复跑。",
        table(["负载 Hz","条件","主测 GPU p50/p95/p99/max (ms)","复跑 GPU p50/p95/p99/max (ms)","GPU >1 ms (%)","墙钟错期 (%)"],snn_rows)]
    core=[z for z in p["trials"] if z["mode"]=="body"]
    if core:
        core.sort(key=lambda z:z["rate"])
        sections.append("主测独跑去除爆发步后的放电率为 "+" / ".join(fmt(z["metrics"]["nonburst"]["observed_hz"],3) for z in core)
                        +" Hz。PTX 每 500 步的第 198–202 步对约 25% 的细胞追加驱动；每个全长条件共 100 个爆发步。主测爆发步最高实际放电占比 "
                        +" / ".join(fmt(100*z["metrics"]["burst"]["max_fired_fraction"])+"%" for z in core)+"（包含自然放电）。")
    tail_svg(out/"tail_latency.svg",tail)
    sections.append("![SNN 事件尾延迟](tail_latency.svg)")
    crossfile=out/"crossover"/"coexist.json"
    cross=load(crossover or crossfile) if crossover is not None or crossfile.is_file() else None
    if cross:
        cross_rows=[]
        driver_mib=[]
        for solo,joint in zip(cross["trials"][::2],cross["trials"][1::2]):
            assert solo["mode"]=="body" and joint["mode"]=="joint" and solo["rate"]==joint["rate"]
            rows=[solo,joint]
            for z in rows:
                if z.get("body_driver_mem_before"):
                    driver_mib.append((z["body_driver_mem_before"]["free"]-z["body_driver_mem_after"]["free"])/2**20)
            gap=(joint["epoch_ns"]-solo["epoch_ns"])/1e9-solo["duration_s"]
            cross_rows.append([rates[solo["rate"]],joint["model"].upper(),fmt(gap),
                               pair(rows,("metrics","all","event_ms","p95"),3),
                               pair(rows,("metrics","all","event_ms","p99"),3),
                               pair(rows,("metrics","all","wall_miss_fraction"),2,100),
                               acceptance(joint)])
        sections.extend(["### 相邻时段交叉对照",
            "按表序连续测四对，每对先独跑 GPU 身体，再加载模型做同率同卡，各 10,000 步。本表每格两数为相邻独跑 / 同卡，间隔为上一组计时结束到下一组计时开始的实测时间；两组之间不穿插其他负载。",
            table(["Hz","模型","计时间隔 s","GPU p95 ms","GPU p99 ms","墙钟错期 %","同卡按时/请求"],cross_rows)])
        if driver_mib:
            effect=(f"均为 {driver_mib[0]:.2f}" if max(driver_mib)==min(driver_mib) else
                    f"为 {min(driver_mib):.2f}–{max(driver_mib):.2f}")
            sections.append(f"交叉组 {len(driver_mib)} 次身体分配的 CUDA 驱动空闲差（cuMemGetInfo，分配前减分配后）{effect} MiB。数组精确大小 248.03 MiB；驱动差值会计入分配粒度与同期桌面活动，账本预算为 256 MiB。")
        note=windows_summary([(crossover or crossfile,"crossover",cross)])
        if note:
            sections.append("相邻交叉组："+note)
    overlap=[]
    for rate,hz in rates.items():
        for model in ("2b","4b"):
            z=duo(("joint",model,rate))
            if not any(value(d,"metrics","overlaps_llm_service") for d in z):
                continue
            overlap.append([hz,model.upper(),pair(z,("metrics","overlaps_llm_service","ticks"),0),
                            pair(z,("metrics","overlaps_llm_service","event_ms","p99"),3),
                            pair(z,("metrics","outside_llm_service","event_ms","p99"),3),
                            pair(z,("metrics","overlaps_llm_service","service_ms","p99"),3)])
    if overlap:
        sections.extend(["按 SNN 内核发射至事件同步的主机区间是否与 LLM 服务区间相交分组。该方法能定位请求期间的慢步，无法区分两个内核在 SM 上并行还是分时调度。",
            table(["负载 Hz","模型","相交 tick 数","相交 GPU p99 ms","其余 GPU p99 ms","相交 tick 主机服务 p99 ms"],overlap)])
    llm=[]
    for rate,hz in rates.items():
        for model in ("2b","4b"):
            for mode in ("llm","joint","cpu"):
                key=mode,model,rate
                if not exists(key):
                    continue
                rows=duo(key)
                llm.append([hz,label(mode,model),pair(rows,("ttft_ms","p95")),pair(rows,("tpot_ms","p95")),
                            pair(rows,("m4_service_ms","p95")), " / ".join(acceptance(z) for z in rows),
                            pair(rows,("metrics","all","service_ms","p99"),3) if mode!="llm" else "·",
                            pair(rows,("metrics","all","wall_miss_fraction"),2,100) if mode!="llm" else "·"])
    if llm:
        sections.extend(["### 每 200 ms 的两词元请求",
            "每个墙钟窗口从四个群的放电计数构造 4 个连续槽，追加固定查询槽，清空 KV 后贪心生成 2 个词元。TTFT 含槽构造；TPOT 是第一个到第二个词元的间隔。服务时间另含第二个预测位置的隐态、全词表熵及四通道 M4 投影。LLM 独跑用对应放电率的独跑 SNN 实测快照，无身体 CUDA 上下文。CPU 身体为 256 个 Izhikevich 细胞、2,048 条递归连接，采用同一请求与回写逻辑。",
            table(["负载 Hz","条件","TTFT p95 ms","TPOT p95 ms","M4 服务 p95 ms","按时/请求（主 / 复）","身体主机服务 p99 ms","身体墙钟错期 %"],llm)])
        cpu_ranges=[]
        for rate in rates:
            vals=[value(z,"metrics","nonburst","observed_hz") for d in (p,r) for z in d["trials"]
                  if z["mode"]=="cpu" and z["rate"]==rate]
            if vals:
                cpu_ranges.append(f"{min(vals):.2f}–{max(vals):.2f} Hz")
        if cpu_ranges:
            sections.append("CPU 行沿用相同的低/高驱动参数；CPU 小身体实测非爆发放电率为 "+" / ".join(cpu_ranges)
                +"。它保留 GPU 身体 0.256% 的细胞和 0.0256% 的连接，反馈仍写 64 个细胞；这是减小身体规模换时限的方案。")
        ratio=[]
        for rate,hz in rates.items():
            for model in ("2b","4b"):
                a,b=duo(("joint",model,rate)),duo(("llm",model,rate))
                if not all(a+b):
                    continue
                q=[ " / ".join(fmt(value(x,k,"p95")/value(y,k,"p95")) if value(y,k,"p95") and value(x,k,"p95") is not None else "·"
                                for x,y in zip(a,b)) for k in ("ttft_ms","tpot_ms")]
                ratio.append([hz,model.upper(),*q])
        if ratio:
            sections.append(table(["负载 Hz","模型","同卡/独跑 TTFT p95 倍数","同卡/独跑 TPOT p95 倍数"],ratio))
        joint=[z for d in (p,r) for z in d["trials"] if z["mode"]=="joint"]
        if joint:
            total=sum(z["requests"] for z in joint)
            ok=sum(z["accepted"] for z in joint)
            stale=sum(z["stale_commits"] for z in joint)
            audits=sum(z["audit_count"] for z in joint)
            note=windows_summary([(primary,"primary",p),(replay,"replay",r)])
            sections.append("两轮同卡："+(note or f"按时写入 {ok}/{total}。")+f"陈旧提交 {stale} 个。过期结果在主机门控处丢弃，若复制跨过期限，在下一个细胞内核运行前还原电流。{audits} 次已接受写入均保存 64 个接收细胞的写前状态与下一步 GPU 实值，按写入电流和零 M4 电流分别重算；通过标准为最大状态误差 <0.01 且至少一个接收者有可辨效应。")
    mem,memplot=[],[]
    for mode,model in (("body",None),("llm","2b"),("joint","2b"),("cpu","2b"),("llm","4b"),("joint","4b"),("cpu","4b")):
        groups=[[z for z in index.values() if z["mode"]==mode and z["model"]==model] for index in ix]
        if not any(groups):
            continue
        used=[max((z["peak_used_mib"] for z in group),default=None) for group in groups]
        free=[min((z["min_free_mib"] for z in group),default=None) for group in groups]
        mem.append([label(mode,model)," / ".join(fmt(v,0) for v in used)," / ".join(fmt(v,0) for v in free),
                    " / ".join(("是" if v>=512 else "否") if v is not None else "·" for v in free)])
        en={"body":"SNN alone","llm":"LLM alone","joint":"GPU SNN","cpu":"CPU body"}[mode]
        memplot.append(((f"{model.upper()} | " if model else "")+en, free))
    sections.extend(["### 同卡显存水位",
        "NVML 约每 10 ms 读取整张卡，包含桌面；下表每轮取两个放电率中的最坏采样值。MiB 按 2²⁰ 字节计。",
        table(["条件","采样占用峰值 MiB","采样最小空闲 MiB","余量 ≥512 MiB"],mem)])
    memory_svg(out/"vram_coexist.svg",memplot)
    sections.append("![稳态显存水位](vram_coexist.svg)")
    audit_path=out/"coexist_audit.json"
    if audit_path.is_file():
        raw=list(json.loads(audit_path.read_text(encoding="utf-8")).get("runs",{}).values())
        if raw and all("witness_tick_synced_after_deadline" in z for z in raw):
            consumed=sum(z["witnesses"] for z in raw)
            late=sum(z["witness_tick_synced_after_deadline"] for z in raw)
            sections.append(f"全套原始记录共 {consumed} 个同卡 M4 见证。逐项把接收细胞下一步内核完成同步的 QPC 时间与原请求截止对比，跨期 {late} 次。")
    return "\n\n".join(sections)+"\n"
