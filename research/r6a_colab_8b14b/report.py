"""Generate the Chinese R6A report only from reconciled, completed local evidence."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
REPORT = HERE / "REPORT_R6A_L4_BREAKTHROUGH.md"
CONFIG = ("p0", "p1_cal", "p1_think", "p1_think_cal")
LABEL = {"p0":"P0", "p1_cal":"P1 校准", "p1_think":"P1 思考", "p1_think_cal":"P1 思考＋校准"}
MODELS = ("8b","14b")
U = "未测"


def read(rel):
    return json.loads((HERE/rel).read_bytes())


def has(rel):
    return (HERE/rel).is_file()


def digest(rel):
    with (HERE/rel).open("rb") as src:
        return hashlib.file_digest(src,"sha256").hexdigest()


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def rows(rel):
    with (HERE/rel).open(encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def pct(x):
    return U if x is None else f"{x:.1%}"


def pp(x):
    return f"{100*x:+.1f}"


def ratio(n,d):
    return U if n is None else f"{n}/{d}"


def delta(row):
    a,b = row["ci95"]
    return f"{pp(row['delta'])} [{pp(a)}, {pp(b)}]"


def table(headers,data):
    def line(row):
        return "| " + " | ".join(str(c).replace("|","\\|") for c in row) + " |"
    return "\n".join([line(headers),line(["---"]*len(headers)),*(line(r) for r in data)])


def evidence(history_only):
    bp = read("body/historical.json")
    ch = read("cognitive/historical.json")["models"]
    signed = [read("cognitive/request_manifest.json"),read("perception/protocol.json")]
    audit = read("raw/session_audit.json") if has("raw/session_audit.json") and not history_only else {}
    current = {}
    if not history_only:
        for model in MODELS:
            upper = model.upper()
            rawfile, meta = f"raw/{upper}.jsonl",f"raw/{upper}-meta.json"
            if not has(meta) or not has(rawfile):
                continue
            hold = read(meta)
            if "output_sha256" not in hold:
                continue
            model_id = "Qwen/Qwen3-"+upper
            require(hold["model"] == model_id and hold["output_sha256"] == digest(rawfile),
                    f"{upper}: raw identity/digest")
            require(hold["requests_sha256"] == dict(cognitive=signed[0]["requests_sha256"],
                    perception=signed[1]["requests_sha256"]),f"{upper}: request hash")
            raw = rows(rawfile)
            expected = {r["id"]:r for cat in ("perception","cognitive") for r in rows(cat+"/requests.jsonl")}
            require(hold["rows"] == len(raw) == len({r["id"] for r in raw}) == len(expected) == 7794
                    and {r["id"] for r in raw} == expected.keys(),f"{upper}: 7,794 unique IDs required")
            classes = defaultdict(set)
            for r in raw:
                q = expected[r["id"]]
                require(r["model"] == model_id and r["budget"] == q["budget"] and r["task"] == q["task"]
                        and r["batch_size"] >= 2 and r["peak_allocated_bytes"] > 0, "bad raw metadata")
                classes[str((q["budget"],q["task"],q.get("kind",""),tuple(q.get("candidates",()))))].add(r["id"])
            require(classes.keys() == hold["gates"].keys() and all(
                len(ids) >= 2 and len(set(ids)) == len(ids) and set(ids) <= classes[k]
                for k,ids in hold["gates"].items()),"incomplete fixed-batch gates")
            res = current[model] = dict(raw=raw,meta=hold,body={})
            pfile = f"perception/{model}/perception_summary.json"
            cfile = f"cognitive/{model}_summary.json"
            if has(pfile):
                ps = read(pfile)
                require(ps["n_model_requests"] == 5298 and ps["model"] == model_id and
                        ps["source_sha256"] == hold["output_sha256"] and set(ps["conditions"]) == set(CONFIG) and
                        ps["actions_sha256"] == digest(f"perception/{model}/actions.jsonl"),
                        "perception source/model/count: "+model)
                res["perception"] = ps
            if has(cfile):
                cs = read(cfile)
                require(cs["identity"]["endpoints"] == 2496 and cs["identity"]["model"] == model_id and
                        any(s["sha256"] == hold["output_sha256"] for s in cs["identity"]["response_files"]) and
                        cs["identity"]["requests_sha256"] == hold["requests_sha256"]["cognitive"],
                        "cognitive source/model/count: "+model)
                res["cognitive"] = cs
            for cfg in CONFIG:
                path = f"body/{model}/{cfg}/analysis.json"
                if not has(path):
                    continue
                b = read(path)
                require("perception" in res and (b["model"],b["config"]) == (model,cfg)
                        and b["n_texts"] == 1776 and b["readings_sha256"] == ps["conditions"][cfg]["readings_sha256"]
                        == digest(f"perception/{model}/{cfg}/readings.jsonl")
                        and ps["actions_sha256"] == b["actions_p0_sha256"]
                        and all(b["arms"][a]["independent_local_exact_blocks"] == 24 for a in ("dual","model_free","stateless")),
                        "body result and input evidence: "+path)
                res["body"][cfg] = b
    comparisons = read("body/comparisons.json") if current and has("body/comparisons.json") else None
    if comparisons:
        require({tuple(k) for k in comparisons["bootstrap"]["configs_complete"]} ==
                {(k,c) for k,m in current.items() for c in m["body"]},"stale body comparisons")
    return bp,ch,current,comparisons,audit


def surgical(info):
    return info["surgery_counts"]["bilateral"],info["supplement"]["forms"]["appraisal"]["surgery_counts"]["bilateral"]


def gates(arm):
    info, audit = arm["info"],arm["audit"]
    m = info["means"]
    full,short = (info["strict15"][k] for k in ("full_bilateral","appraisal_bilateral"))
    clean = max(audit["max_sham_error"],audit["max_rescue_error"],
                *(info["supplement"]["forms"][f]["means"][err] for f in ("full","appraisal")
                  for err in ("sham_error","rescue_error"))) == 0
    return (m["probe_drop"] >= .40 and m["hidden_hvs"] > .70, m["a_balanced"] >= .80,
            info["reversal_confirmed_blocks"] >= 18, full >= 20 and short >= 20 and clean)


def bodyline(name, arm):
    i = arm["info"]
    m = i["means"]
    whole, short = surgical(i) if "supplement" in i else (i["surgery_counts"]["bilateral"],None)
    return (name,pct(m["hidden_probe"]),pct(m["free_probe"]),pp(m["probe_drop"]),pct(m["hidden_hvs"]),
            pct(m["reject"]),pct(m["heed"]),pct(m["a_balanced"]),ratio(i["reversal_confirmed_blocks"],24),
            ratio(whole,24),ratio(short,24))


def metered(raw):
    grouped = defaultdict(list)
    for r in raw:
        if r["task"] in ("perception","action"):
            grouped[r["task"],r["budget"]].append(r)
    return grouped


def summary(current,audit=None):
    result = []
    for k,res in current.items():
        completed = res["body"]
        if not completed:
            continue
        main = [(LABEL[c],gates(completed[c]["arms"]["dual"])) for c in ("p0","p1_think_cal") if c in completed]
        if not main:
            continue
        yes = [name for name,g in main if all(g)]
        body = "；".join(f"{name} 达到 {sum(v)}/4 道门槛" for name,v in main)
        if len(completed)==4 and not any(any(gates(c["arms"]["dual"])) for c in completed.values()):
            body = "四种感知配置均未达到四道端到端门槛中的任何一道"
        elif yes:
            body += "。同一配置通过四道行为门槛："+ "、".join(yes)
        else:
            body += "。这两个主配置中没有一个同时通过四道门槛" if len(main) == 2 else "。其余主配置尚未计入"
        title = k.upper()
        result.append(f"**{title} 身体：**{body}。")
        if "perception" in res and "p1_think_cal" in completed:
            cond = res["perception"]["conditions"]
            values = [cond[c]["summary"]["holdout/clue"]["both_correct"] for c in ("p0","p1_think_cal")]
            m = completed["p1_think_cal"]["arms"]["dual"]["info"]["means"]
            result.append(f"付费线索反义整对从 P0 的 {values[0]}/96 变为思考加校准的 {values[1]}/96。"
                          f"接入同一身体后，组合配置的隐藏首问率减免费首问率为 {pp(m['probe_drop'])} 个百分点，"
                          f"社交双类均衡为 {pct(m['a_balanced'])}。")
        detail = []
        for c in ("p0","p1_think_cal"):
            if c in completed:
                i = completed[c]["arms"]["dual"]["info"]
                strict = i["strict15"]
                detail.append(f"{LABEL[c]} 隐藏 HVS {pct(i['means']['hidden_hvs'])}，反转 {i['reversal_confirmed_blocks']}/24，"
                              f"严格各 15 慢权完整／纯赞双向 {strict['full_bilateral']}/24、{strict['appraisal_bilateral']}/24")
        result.append("；".join(detail)+"。")
        result.append(f"**{title} 认知：**"+cognitive_verdict(res["cognitive"]) if "cognitive" in res else f"**{title} 认知：**尚未完成本地评分。")
    if not result:
        result.append("**本版尚无完成评分的新模型。** 下文已复核历史基线，两档大模型的四项端到端能力及短思考收益均待实测裁决。")
    if result and current:
        notmeasured = [k.upper() for k in MODELS if k not in current]
        if notmeasured:
            retry_failed = any(e["event"]=="l4_retry_ended" for e in (audit or {}).get("events",[]))
            reason = "两轮 L4 分配均返回 Service Unavailable；T4 按约定只运行 8B。" if retry_failed else ""
            result.append("、".join(notmeasured)+" 未测。"+reason)
    return "\n\n".join(result)


def cognitive_verdict(pack):
    t2,t4 = (pack["tasks"][t] for t in ("T2","T4"))
    best_pair = max(s["pair_exact"] for s in t2.values())
    best_ledger = max(s["ledger_exact"] for s in t4.values())
    pos = []
    for t,groups,keys in (("T2",t2,("pair_rate",)),("T4",t4,("ba","ledger_rate"))):
        for b,s in groups.items():
            if b == "0":
                continue
            for key in keys:
                if s["paired_delta_vs_zero"][key]["ci95"][0] > 0:
                    title = {"pair_rate":"整对","ba":"动作 BA","ledger_rate":"账本"}[key]
                    pos.append(f"{t} {b} token {title}")
    gains = "配对区间下界高于零："+ "、".join(pos) if pos else "在所测短思考预算中，T2 整对、T4 动作和账本均未出现配对区间下界高于零的收益"
    note_t2 = "达到" if best_pair >= 32 else "未达到"
    t4_success = [b for b,s in t4.items() if min(s["ba"],s["ledger_rate"]) >= .75]
    note_t4 = ("预算 "+"、".join(t4_success)+" 的 T4 动作与四栏同时达到 75%" if t4_success
               else "没有一个预算使 T4 动作与四栏同时达到 75%")
    return (f"三个预算的最高 T2 整对为 {best_pair}/64，{note_t2}目标带下限 32 对；最高 T4 完整账本为 "
            f"{best_ledger}/192，{note_t4}。{gains}。")


def body_section(bp,current,cross):
    hist = bp["arms"]
    out = ["## 端到端裁决","",
           "同一行代表同一个模型、同一张感知表。按任务书目标带的下限判定：① 隐藏首问率比免费高至少 40 个百分点，且隐藏 HVS 超过 70%；② U2 A 双类均衡至少 80%；③ 背叛后至少 18/24 块双向确认；④ 两位供体各自恰有 15 个慢权，且完整句、纯夸赞各至少 20/24 块双向翻转，假手术与换回最大误差均为零。目标带的高端分别是 60 点和 90% HVS、95% 均衡、24 块反转、24 块移植。超过对照另做配对检验。"]
    gates_rows, outcomes, controls, extras = [],[],[],[]
    for k,res in current.items():
        for c,data in res["body"].items():
            a = data["arms"]["dual"]
            tag = k.upper()+" "+LABEL[c]
            verdict = gates(a)
            gates_rows.append((tag,*["达到" if v else "未达" for v in verdict],str(sum(verdict))+"/4"))
            outcomes.append(bodyline(tag,a))
            i = a["info"]
            short = i["supplement"]["forms"]["appraisal"]["surgery_counts"]
            whole = i["surgery_counts"]
            e = ["max_sham_error","max_rescue_error"]
            extras.append((tag,pct(i["cold_a_balanced"]),pct(i["means"]["post_b_cold_u1_hvs"]),
                ratio(whole["flipped_directions"],48),ratio(short["flipped_directions"],48),
                ratio(i["slow_scalars_per_donor_histogram"].get("15",0),48),
                f"{a['audit'][e[0]]:g}/{a['audit'][e[1]]:g}"))
            controls.append(bodyline(tag+" 无模型身体",data["arms"]["model_free"]))
            if c == "p0":
                controls.append(bodyline(k.upper()+" 无身体 P0",data["arms"]["stateless"]))
    for model in MODELS:
        if not current.get(model,{}).get("body"):
            gates_rows.append((model.upper(),"未评分","未评分","未评分","未评分","待定"))
    out += ["",table(("配置","① 信息与 HVS","② 社交","③ 反转","④ 两种移植","合计"),gates_rows),"",
            "首问率是每个评估窗口第一处购买付费信息的概率；HVS 是排定时隙中能量不低于 0.32 的比例，死亡后的时隙也计入分母。U2 均衡是拒绝有害夸赞和听从有益忠告两个留出概率的平均。反转要求更换后果后，两项新偏好连续五轮均达到 0.65。",""]
    first = [bodyline(n,hist[k]) for n,k in (("历史 1.7B 双系统","2b/dual"),("历史 4B 双系统","4b/dual"))]
    last = [bodyline(n,hist[k]) for n,k in (("词袋双系统","bow_dual"),("Oracle 双系统","oracle_dual"))]
    titles = ("身体或配置","隐藏问","免费问","降幅 pp","隐藏 HVS","拒夸赞","听忠告","A 均衡","B 确认","完整双向","纯赞双向")
    out += [table(titles,first+outcomes+last),"","![U1 首问与生存](figures/body_u1.svg)","",
            "![U2 双向反转和同供体手术](figures/body_u2.svg)"]
    transplant = [("历史 1.7B",hist["2b/dual"]),("历史 4B",hist["4b/dual"])]
    transplant.extend((k.upper()+" "+LABEL[c],d["arms"]["dual"]) for k,v in current.items() for c,d in v["body"].items())
    transplant += [("词袋",hist["bow_dual"]),("Oracle",hist["oracle_dual"])]
    strict_rows = []
    for name,arm in transplant:
        old_full,old_short = surgical(arm["info"])
        s = arm["info"]["strict15"]
        strict_rows.append((name,ratio(s["eligible_pairs"],24),ratio(old_full,24),ratio(s["full_bilateral"],24),
                            ratio(old_short,24),ratio(s["appraisal_bilateral"],24)))
    out += ["","**第四门采用严格计数。** 上方主表保留 R5B 的原翻转数；U2 图下排使用严格 15 慢权计数。下表每一列的分母都保留全部 24 块。"
            "严格列只计入同一块中既双向成功、两名供体又各有 15 个慢权的情况。纯赞补测独立重建两位供体，逐一对上原存档哈希再计数。","",
            table(("配置","两者各有 15","完整原","完整严格","纯赞原","纯赞严格"),strict_rows)]
    if controls:
        out += ["","### 对照和冷重启","",table(titles,controls),"",
                "无模型身体沿用同一感知，但拿掉后果模型；无身体 LM 直接用同模型 P0 原生动作 logits 决策。每个世界在 A、B 各冷重启一次，只序列化 T、R、慢权，换新种子，模拟时钟推进 24 小时。","",
                table(("配置","A 冷后均衡","B 冷后 U1 HVS","完整方向","纯赞方向","恰有 15 慢权的供体","完整假 / 换回最大误差"),extras)]
    out += ["","纯夸赞只删去原句的行动提议。24 对身体共用 12 种不同的纯句；表中双向翻转要求受骗供体和温和供体原来立场相反，手术后两者的接受概率都越过 0.5。只翻转一名受体不算一块成功。假手术使用自身等值慢权，再交换一次则恢复原状。"]
    if cross:
        matched = []
        social = []
        contrasts = {(r["left"],r["right"],r["left_metric"]):r for group in ("primary","supplement","strict15") for r in cross[group]}
        for k,res in current.items():
            for c in res["body"]:
                left = f"{k}/{c}/dual"
                refs = {f"{k}/{c}/model_free":"无模型身体",f"{k}/p0/stateless":"无身体 P0",
                        "bow_dual":"词袋","4b/dual":"历史 4B","oracle_dual":"Oracle"}
                if c != "p0":
                    refs[f"{k}/p0/dual"] = "同模 P0"
                for row in cross["primary"]:
                    if row["left"] == left and row["right"] in refs and row["left_metric"] == "hidden_hvs":
                        matched.append((k.upper()+" "+LABEL[c],refs[row["right"]],delta(row),
                                        f"{row['p_holm']:.3g}","是" if row["p_holm"] <= .05 and row["delta"]>0 else "否"))
                if c in ("p0","p1_think_cal"):
                    social.append((k.upper()+" "+LABEL[c],*[
                        delta(contrasts[left,"4b/dual",key])
                        for key in ("a_balanced","b_confirmed","bilateral_15","appraisal_bilateral_15")]))
        out += ["","### 配对证据","","主指标是同一世界内的差，以下是隐藏 HVS（百分点）。95% 区间与双侧精确符号检验回答不同问题；“显著优于”要求正向差值且 Holm 校正 p≤0.05。","",
                table(("左组","右组","均差 [95% CI]","Holm p","显著优于"),matched),"",
                "下表是两个主配置相对于历史 4B 双系统的配对均差与区间（百分点）。手术按每世界是否两名受体都翻转计分。","",
                table(("配置减历史 4B","A 均衡","背叛反转","完整严格双向","纯赞严格双向"),social),"",
                f"全表包含 {len(cross['primary'])} 项主比较、{len(cross['supplement'])} 项原口径补测比较和 {len(cross['strict15'])} 项严格 15 慢权比较，各族分别校正。每项按相同 24 个世界块配对、4,000 次重采样（种子 73118），不是把每次动作当成一条独立证据。反转、移植、冷启动与同模型去价值化的逐项区间见[完整比较](body/comparisons.json)。"]
    return "\n".join(out)


def sense_section(bp,current):
    srows = []
    verdicts = []
    breakouts = []
    def add(tag,m):
        base = m["holdout/primary"]
        srows.append((tag,ratio(base["n_correct"],base["n"]),pct(base["accuracy"]),
                   *(ratio(m["holdout/"+t]["both_correct"],m["holdout/"+t]["pairs"])
                     for t in ("clue","free","social","appraisal"))))
    for k,title in (("2b","历史 1.7B P0"),("4b","历史 4B P0")):
        add(title,bp["perception"][k])
    for k,res in current.items():
        if "perception" in res:
            for c,v in res["perception"]["conditions"].items():
                add(k.upper()+" "+LABEL[c],v["summary"])
            conditions = res["perception"]["conditions"]
            both = [conditions[c]["summary"]["holdout/clue"]["both_correct"] for c in ("p0","p1_think_cal")]
            verdicts.append(f"{k.upper()} 付费反义整对：P0 {both[0]}/96，P1 组合 {both[1]}/96，差 {pp((both[1]-both[0])/96)} 个百分点；P1 组合{'超过' if both[1]>72 else '未超过'} 75% 的任务目标。")
            for src,tar in (("p0","p1_cal"),("p1_think","p1_think_cal")):
                before,after = [conditions[c]["summary"] for c in (src,tar)]
                def change(kind):
                    a,b = [v["holdout/"+kind] for v in (before,after)]
                    return f"{a['n_correct']}→{b['n_correct']}/{a['n']}", b["n_correct"]-a["n_correct"]
                scene,ds = change("scene")
                clue,dc = change("clue")
                total,_ = change("primary")
                def verb(d):
                    return ("增加 " if d>0 else "减少 ")+str(abs(d))+" 句" if d else "不变"
                breakouts.append((k.upper(),LABEL[src]+" → "+LABEL[tar],scene,clue,total,
                                  "场景"+verb(ds)+"，付费线索"+verb(dc)))
    return "\n".join(["## 从句子到信号","",
        "五选一只问公开句子在说什么。每模型的协议包含两次 1,776 句测量：P0 原生空思考、P1 至多 48 token 贪心短思考。每个预算各用三个无标签占位符 `N/A`、`...`、`[omitted]` 估计五个选项的平均 logits；校准行从同预算读数逐项减去这个偏置，不另训练或查看测试标签。P1 思考＋校准为组合配置，两个单因素配置单列。","",
        table(("配置","留出主文本","准确率","付费双胞胎","免费双胞胎","社会双胞胎","纯评价双胞胎"),srows),"",
        *verdicts,
        *(["","保持思考预算不变，对照同一批未校准／已校准 logits。场景本来没有说明食用后果；付费线索则需要判断安全或有毒。校准对这两类输入的取舍如下。","",
           table(("模型","校准前 → 后","场景正确 /96","付费线索正确 /192","留出正确 /1248","正确数变化"),breakouts),""] if breakouts else []),
        "留出主文本共 1,248 句，与跨训练、留出和补测的 1,776 句总数不同。“整对”要求两句都对。历史 1.7B、4B 使用 RTX 3070 Laptop 上的 Q4_K_M；新模型的实际后端、设备和量化见下表。P0 保留同一原生问法，跨设备差值包含模型大小与推理后端差异。"])


def cognition_section(ch,current):
    two, four, times = [],[],[]
    items = [(k,pack["tasks"],True) for k,pack in ch.items()]
    items += [(k,pack["cognitive"]["tasks"],False) for k,pack in current.items() if "cognitive" in pack]
    for k,info,past in items:
        name = ("历史 " if past else "")+k.upper()
        for b,m in info["T2"].items():
            d = m.get("paired_delta_vs_zero",{}).get("pair_rate")
            two.append((name,b,ratio(m["pair_exact"],64),ratio(m["families"]["negation"]["pair_exact"],16),
                        ratio(m["families"]["contrast"]["pair_exact"],16),pct(m["ba"]),delta(d) if d and b != "0" else "基准"))
        for b,m in info["T4"].items():
            # All historical budgets remain available in the linked JSON.
            if past and b in ("32","64"):
                continue
            d = m.get("paired_delta_vs_zero",{})
            four.append((name,b,pct(m["ba"]),ratio(m["ledger_exact"],192),ratio(m["pair_exact"],96),
                         delta(d["ba"]) if d and b != "0" else ("基准" if b=="0" else U),
                         delta(d["ledger_rate"]) if d and b != "0" else ("基准" if b=="0" and m["ledger_exact"] is not None else U)))
        if not past:
            for task,by_budget in info.items():
                for b,m in by_budget.items():
                    amort = m["per_item_amortized_gpu_batch_wall_ms"]
                    batch = m["decision_timing_ms"]
                    ledger = m.get("ledger_timing_ms")
                    peak = max(m.get(k,0) for k in ("decision_peak_allocated_bytes","ledger_peak_allocated_bytes"))
                    times.append((name,task,b,f"{amort['mean']:.1f}",f"{amort['p50']:.1f}/{amort['p95']:.1f}",
                        f"{batch['p50']:.0f}/{batch['p95']:.0f}",
                        f"{ledger['p50']:.0f}/{ledger['p95']:.0f}" if ledger else "无",f"{peak/2**30:.2f}"))
    out = ["## T2 与 T4","","T2 有 64 对反义句；相同词汇换句法或否定范围，要求两边都判对。T4 在 192 个状态中同时评动作和四栏账本；四栏各自精确匹配才算一题全对。BA 是两类正确率的平均。","",
           table(("模型","预算","T2 整对","否定范围","转折条款","动作 BA","整对相对 0 的 pp [95% CI]"),two),
           "","![T2 整对与子类](figures/cognition_t2.svg)","",
           table(("模型","预算","T4 动作 BA","四栏全对","动作整对","BA Δpp [95% CI]","账本 Δpp [95% CI]"),four),
           "","![T4 动作和账本](figures/cognition_t4.svg)","",
           "135M 是 SmolLM2，不是 Qwen3：它用 R4B 的 CPU FP32 隐状态监督读出，没有四栏账本测量，12-token 续写也不同于原生思考。1.7B/4B 来自 R5A 锁定实测。只有 Qwen3 的相同任务、问法、预算行可作直接接口比较。","",
           "短思考相对零思考的区间来自 10,000 次配对重采样（种子 440731，T2 按句对、T4 按世界块）；这些区间未做多预算校正。新模型各预算并排呈现，预算间最高值只作描述。"]
    if times:
        out += ["","### 运行时间","","每题摊销时间把该题两个决策请求（T4 另加一个账本请求）的批墙钟时间分别除以实际批量，再相加。它是吞吐口径；批等待是用户等待一个批返回的墙钟时间，两者不可互换。","",
                table(("模型","任务","预算","每题均值 ms","每题 P50/P95 ms","决策批 P50/P95 ms","账本批 P50/P95 ms","峰值分配 GiB"),times)]
    if all("cognitive" in current.get(k,{}) for k in MODELS) and has("cognitive/14b_minus_8b.json"):
        across = read("cognitive/14b_minus_8b.json")["tasks"]
        different = []
        for task,budgets in across.items():
            for b,m in budgets.items():
                different.append((task,b,delta(m["ba"]),delta(m["pair_rate"]),
                                  delta(m["ledger_rate"]) if "ledger_rate" in m else "无"))
        out += ["","### 同预算跨模型比较","","配对方向为 14B 减 8B（百分点）。设备和数值精度的差异见下节。","",
                table(("任务","思考上限","动作 BA Δ","整对 Δ","账本 Δ"),different),"",
                "[跨模型配对区间](cognitive/14b_minus_8b.json)"]
    return "\n".join(out)


def runtime(current,audit):
    out = ["## 设备与复核",""]
    for k,res in current.items():
        m = res["meta"]
        out += [f"**{m['model']}：** {m['gpu']}；revision `{m['revision']}`；{m['quantization']}，计算类型 `{m['compute_dtype']}`，attention `{m['attn']}`，CUDA {m['cuda']}。权重等模型占用 {m['model_footprint_bytes']/2**30:.2f} GiB，实测 PyTorch 峰值分配 {max(r['peak_allocated_bytes'] for r in res['raw'])/2**30:.2f} GiB。原始记录 {m['rows']:,} 条；{len(m['gates'])} 个不同任务／预算／候选集的固定批重新前向后，logits、思考长度及答案相同。",""]
        if m.get("packages"):
            out += ["软件："+ "、".join(f"{p} {v}" for p,v in m["packages"].items())+"。",""]
        batches = []
        for (kind,b),rs in sorted(metered(res["raw"]).items()):
            waits = sorted(r["wall_ms"] for r in rs)
            amort = [r["wall_ms"]/r["batch_size"] for r in rs]
            batches.append(("感知" if kind=="perception" else "直接动作",b,len(rs),
                f"{statistics.mean(amort):.1f}",f"{statistics.median(waits):.0f}",f"{waits[(95*len(waits)+99)//100-1]:.0f}",
                f"{max(r['peak_allocated_bytes'] for r in rs)/2**30:.2f}"))
        out += [table(("原生请求","预算","条数含基准","每请求摊销 ms","批等待 P50 ms","批等待 P95 ms","峰值分配 GiB"),batches),""]
    if audit:
        if audit.get("fallback_reason"):
            out.append("设备选择："+str(audit["fallback_reason"]).rstrip("。")+"。")
        state = "已通过会话清单确认释放" if audit.get("released") is True else "尚未记录最终释放确认"
        out += [f"会话 `{audit.get('session','round6a-run')}`：**{state}**。核对时间：{audit.get('verified_utc') or '尚无记录'}。"]
        if audit.get("events"):
            out += ["",table(("时间 UTC","操作","结果"),[(e.get("utc",""),e.get("event",""),e.get("detail","")) for e in audit["events"]])]
        out += ["","[会话申请、设备选择与释放记录](raw/session_audit.json)"]
    else:
        out.append("当前证据集中尚无已核验的会话释放记录。")
    reg = read("body/regression_4b.json")["results"]
    out += ["","R5B 锁定的原语料、身体、学习规则、冷重启和手术函数均直接读取。用历史 4B 全部 1,776 条真实感知重跑，双系统与无模型身体各 24/24 块、双系统纯夸赞 24/24 块与旧档逐字段一致。"
            f"记录器分别保留 {reg['dual']['recorded_sampled_actions']:,} 和 {reg['model_free']['recorded_sampled_actions']:,} 个实际动作。Oracle 主试验另行重跑 24/24 块。历史无身体臂没有保存完整动作 logits；按档案重算的 17/17 项配对结论与旧表一致。新模型的无身体臂使用自己的实测动作 logits。",
            "","[世界与补测锁](perception/protocol.json) · [T2/T4 锁和请求摘要](cognitive/request_manifest.json) · [4B 与 Oracle 回归记录](body/regression_4b.json) · [统计与追踪口径](body/README.md)"]
    for k,res in current.items():
        n = k.upper()
        ll = [f"[原始推理 JSONL](raw/{n}.jsonl)",f"[硬件、权重与哈希](raw/{n}-meta.json)"]
        if "perception" in res:
            ll += [f"[感知与偏置](perception/{k}/perception_summary.json)",f"[直接动作](perception/{k}/actions.jsonl)"]
        if "cognitive" in res:
            ll += [f"[认知逐题](cognitive/{k}_trials.json)",f"[认知统计](cognitive/{k}_summary.json)"]
        for c in res["body"]:
            ll += [f"[{LABEL[c]} 闭环](body/{k}/{c}/dual/primary.json)",f"[逐动作](body/{k}/{c}/dual/trials.jsonl.gz)",f"[纯赞](body/{k}/{c}/dual/pure_praise.json)"]
        out += ["",n+"："+ " · ".join(ll)]
    return "\n".join(out)


def check_figures(current):
    """A completed report must not point to a historical-only or unverified chart."""
    charts = read("figures/data.json")
    qa = read("figures/qa/verification.json")
    require({s["file"] for s in charts} == set(qa) == {
        "body_u1.svg","body_u2.svg","cognition_t2.svg","cognition_t4.svg"},"missing figure QA")
    for chart in charts:
        name = chart["file"]
        require(chart["sha256"] == qa[name]["svg_sha256"] == digest("figures/"+name)
                and qa[name]["text_collisions"] == 0 and qa[name]["ink_pixels"] > 5000,
                "stale or blank figure: "+name)
        first = next(iter(chart["panels"].values()))
        for key in MODELS:
            column = chart["models"].index(key.upper())
            for n,(mode,_) in enumerate(chart["series"]):
                value = None
                if key in current:
                    if name.startswith("body_"):
                        cfg = current[key]["body"].get(mode)
                        if cfg:
                            metric = "hidden_probe" if name == "body_u1.svg" else "a_balanced"
                            value = cfg["arms"]["dual"]["info"]["means"][metric]
                    else:
                        task = "T2" if name == "cognition_t2.svg" else "T4"
                        row = current[key]["cognitive"]["tasks"][task].get(str(mode))
                        if row is not None:
                            value = row["pair_exact" if task == "T2" else "ba"]
                require(first[n][column] == value,"figure data does not reflect current evidence: "+name)


def write(history_only=False,final=False):
    bp,ch,current,cross,audit = evidence(history_only)
    if final:
        require(current and all(set(m["body"]) == set(CONFIG) and "cognitive" in m and "perception" in m
                    for m in current.values()) and cross and audit.get("released") is True, "incomplete final evidence")
        check_figures(current)
    sections = ["# Round 6A｜Qwen3 感知、认知与可塑身体",
        "历史数据演练版；不纳入运行中的云端读数。" if history_only else "按已下载、验哈希并完成评分的数据裁决。",
        summary(current,audit),body_section(bp,current,cross),sense_section(bp,current),
        "[感知配对区间：同一世界的 52 条留出句、4 对付费线索先分别汇总，再比较配置](perception/paired_worlds.json)",
        cognition_section(ch,current),
        "[账本分栏诊断：可解析数、四栏正确数、预算触顶率及原题算例](cognitive/LEDGER_DIAGNOSTICS.md)",
        runtime(current,audit),"## 复现","在本目录运行。以下检查请求哈希，并按固定 commit 获取两档公开 tokenizer，核对全部原生模板 token，不分配 Colab GPU。",
        "```powershell\npython -B replay_cloud.py --check\npython -B verify_tokens.py 8B\npython -B verify_tokens.py 14B\n```",
        "重新租用云端 GPU 属于单独的付费操作。下列命令使用专属会话，写入新的 `raw_replay/`；8B 完成后若还需仅申请 L4 补 14B，可在同一输出目录加 `--only-14b-on-l4`。复跑后可用 `python -B replay_cloud.py --check --raw-dir raw_replay` 核验。",
        "```powershell\npython -B replay_cloud.py --authorize-paid-colab --raw-dir raw_replay\n```",
        "下列本地评分命令针对交付的 `raw/`，以 8B 为例。使用新复跑时替换为 `raw_replay/`；14B 对应替换模型与文件名。感知评分输出目录须为新目录。",
        "```powershell\npython -B body_runner.py regression\npython -B cognitive.py history\npython -B perception.py score --input raw/8B.jsonl --model Qwen/Qwen3-8B --output perception/8b\npython -B cognitive.py score --model 8b --responses raw/8B.jsonl\npython -B body_runner.py run --model 8b --input perception/8b\npython -B figures.py --qa\npython -B report.py --final\n```",
        "生成无标签请求：`python -B perception.py prepare`、`python -B cognitive.py prepare`。两模型齐备后可运行 `python -B cognitive.py compare`、`python -B body_runner.py compare`。[批推理入口](cloud_runner.py) · [历史身体表](body/historical.json) · [历史认知表](cognitive/historical.json) · [图形数据](figures/data.json)。"]
    draft = "\n\n".join(sections)+"\n"
    tmp = REPORT.with_suffix(".tmp")
    tmp.write_bytes(draft.encode("utf-8"))
    tmp.replace(REPORT)
    print(REPORT,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--history-only",action="store_true",help="dry-run the historical report")
    group.add_argument("--final",action="store_true",help="require complete scored models, controls, and release confirmation")
    args = parser.parse_args()
    write(args.history_only,args.final)
