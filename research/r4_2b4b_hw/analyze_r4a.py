"""Recompute byte ledgers, gate decisions and report from two completed passes."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from hw_meter import write_json

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent/"r4_shared"
M = 2**20


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def exact_buffers(record, tensor):
    a = record["allocations"]
    assert a["offload"] and all(x.split("/")[0]==x.split("/")[1] for x in a["offload"])
    kv = tensor["kv_bytes"][str(record["ctx"])][record["kv"]]
    if abs(kv/M-a["KV"]) > .0051:
        raise ValueError(("KV vs backend", kv, a))
    values = set(e["reported"] for e in record["buffer_trace"] if e["reported"])
    parts = {}
    for key in ("model", "KV", "compute"):
        candidates = [n for n in values if abs(n/M-a[key]) <= .0051]
        if len(candidates)!=1:
            raise ValueError((key, a, values))
        parts[key] = candidates[0]
    assert kv==parts["KV"]
    return parts


def ledger(out, tensor, a, b, joints):
    rows = []
    for x,y in zip(a,b,strict=True):
        assert (x["model"],x["ctx"],x["kv"])==(y["model"],y["ctx"],y["kv"])
        key=x["model"]
        parts = exact_buffers(x,tensor[key])
        assert parts == exact_buffers(y,tensor[key])
        rows.append(dict(model=key,ctx=x["ctx"],kv=x["kv"],model_bytes=parts["model"],
                         kv_bytes=parts["KV"],graph_bytes=parts["compute"],snn_bytes=256*M,
                         accounted_bytes=sum(parts.values())+256*M))
    startup = [z["memory"]["start_free"] for z in a+b]
    startup += [j["baseline_free_mib"]*M for j in joints]
    # Add the largest observed gap between the named buffers and whole-board
    # consumption. This absorbs CUDA contexts, driver pools and desktop drift.
    residuals = []
    index = {(v["model"],v["ctx"],v["kv"]):v for v in rows}
    for z in a+b:
        v=index[z["model"],z["ctx"],z["kv"]]
        residuals.append(z["memory"]["start_free"]-z["memory"]["min_free"]-(v["accounted_bytes"]-256*M))
    for j in joints:
        v=index[j["model"],512,"f16"]
        residuals.append((j["baseline_free_mib"]-j["min_free_mib"])*M-v["accounted_bytes"])
    overhead = max(0, int(max(residuals)))
    for v in rows:
        v["projected_remaining_bytes"]={cap:int(min(startup)+(cap-8)*1024*M-overhead-v["accounted_bytes"])
                                        for cap in (8,12,16)}
    ans=dict(min_startup_free=int(min(startup)),max_startup_free=int(max(startup)),overhead_envelope=overhead,rows=rows)
    write_json(out/"vram_ledger.json",ans)
    return ans


def solo_md(primary, replay):
    lines=["## 单跑：短窗与 517 槽历史", "",
           "短窗分为 5 个无文本连续槽、25 个自然语言 token；中窗将 512 个历史 token 的真实嵌入与 5 个身体槽一次提交给桥。每轮四个模型加载块按 ABBA，复跑 BAAB，块内随机交错输入和生成长度；各场景先预热。每次请求重置 KV，计时不含模型加载和预建输入。TTFT 到第一个 token 可用，TPOT 是其后每个 token 的墙钟间隔。", "",
           "表内三数为首轮 p50 / p95 / p99（ms）。解码吞吐 = 后续 token 数 / 后续耗时；端到端吞吐另计首 token，单 token 没有 TPOT。显存为该输入与生成长度的请求期间实采 NVML 峰值。","",
           "|模型|输入 / 输出|TTFT|TPOT|解码 / 端到端 tok/s|整卡占用峰值 / 空闲低点 MiB|复跑 p95 首 / 后|",
           "|---|---|---:|---:|---:|---:|---:|"]
    tri=lambda v:" / ".join(f"{v[k]:.1f}" for k in ("p50","p95","p99")) if v else "无"
    f=lambda x:f"{x:.1f}" if x is not None else "无"
    gates={}
    for x,y in zip(primary,replay,strict=True):
        assert (x["model"],x["prompt"],x["n"])==(y["model"],y["prompt"],y["n"])
        assert x["ttft"]["n"]==y["ttft"]["n"]
        g=gates.setdefault((x["model"],x["ctx"]), [[],[]])
        g[0].extend(z["ttft"]["p95"] for z in (x,y))
        g[1].extend(z["tpot"]["p95"] for z in (x,y) if z["tpot"])
        lines.append(f"|{x['model']}|{x['prompt']} / {x['n']}|{tri(x['ttft'])}|{tri(x['tpot'])}|"
                     f"{f(x['decode_tps'])} / {f(x['end_to_end_tps'])}|{x['case_peak_used']/M:.0f} / {x['case_min_free']/M:.0f}|"
                     f"{y['ttft']['p95']:.1f} / {f(y['tpot']['p95'] if y['tpot'] else None)}|")
    lines += ["",f"两轮各场景各 {primary[0]['ttft']['n']} 次独立请求，p99 在这一样本量下接近最慢样本。按各输入/输出单元分别计算 p95，以下取两轮最差单元判门。",""]
    heads=[]
    for (model,ctx),(ft,tp) in sorted(gates.items()):
        a,b=max(ft),max(tp)
        verdict = f"{model.upper()}，ctx={ctx}：TTFT {a:.1f} ms（{'过' if a<=200 else '不过'} 200），TPOT {b:.1f} ms（{'过' if b<=50 else '不过'} 50）。"
        lines.append("- "+verdict)
        heads.append(verdict)
    return lines,heads


def main(out):
    from coexist_report import render
    p=out/"primary"; r=out/"replay"
    manifest=read(SHARED/"manifest.json")
    tensor=read(out/"tensor_audit.json")
    bp,br=read(p/"bridge.json"),read(r/"bridge.json")
    cp,cr=read(p/"coexist.json"),read(r/"coexist.json")
    assert all(v["pass"] for q in [bp,br] for v in q.values())
    assert len(cp["trials"])==len(cr["trials"])==14
    subprocess.run([sys.executable,"-B",str(HERE/"audit_solo.py"),"--out",str(out)],check=True)
    subprocess.run([sys.executable,"-B",str(HERE/"audit_coexist.py"),str(p),str(r),str(out/"crossover"),
                    "--output",str(out/"coexist_audit.json")],check=True)
    joints=[j for c in (cp,cr) for j in c["trials"] if j["mode"]=="joint"]
    crossover=[j for j in read(out/"crossover"/"coexist.json")["trials"] if j["mode"]=="joint"]
    v=ledger(out,tensor,read(p/"alloc.json"),read(r/"alloc.json"),joints+crossover)
    solo,heads=solo_md(read(p/"solo.json"),read(r/"solo.json"))
    cache=read(out/"cache_window.json")
    cache_text=["### 已缓存历史的对照","",
                "同一份 512 槽历史先在计时区外构建 KV 并同步回读；新认知窗只处理 5 槽身体和后续生成。两次提交的切分与上表相同。每模型每轮 16 窗，表内是主测 / 复跑 p95（ms）。","",
                "|模型|提前建立 512 槽 KV|新窗 TTFT|新窗 TPOT|新窗 16 token 全程|","|---|---:|---:|---:|---:|"]
    for m,c in cache.items():
        assert c["same_input_sha256"] and c["same_greedy_ids_across_windows_and_passes"] and all(c["archived_solo_ids_match"])
        cache_text.append("|"+m+"|"+"|".join(" / ".join(f"{x:.1f}" for x in c[k]) for k in
                ("rebuild_history_p95_ms","cached_ttft_p95_ms","cached_tpot_p95_ms","cached_16token_window_p95_ms"))+"|")
    cache_text+=["","两种方式的 16 个贪心 token 逐项相同。历史变了就必须维护 KV；表中的提前建立时间不能从第一次请求中删掉。"]
    co=render(cp,cr,out)
    statuses={}
    for j in joints+crossover:
        for status,n in j["job_status"].items():
            if status!="accepted":
                statuses[status]=statuses.get(status,0)+n
    disposition=("未提交原因："+"、".join(f"{k} {n} 次" for k,n in statuses.items())+"（end_of_run 表示身体已结束）。"
                 if statuses else "所有实际创建的请求均已提交。")
    lines=["# Round 4A：RTX 3070 Laptop 8 GiB 上的 2B / 4B", "",
           "## 给总控的选型结论","",
           f"两款 Qwen3 的 Q4_K_M 都能在本卡全层 GPU 推理，并与 100K/8M SNN 同时驻留。两轮、两种负载中，同卡最少还剩 {min(j['min_free_mib'] for j in joints):,.0f} MiB（安全线 512 MiB）。下列是单跑两轮各场景中较差的 p95；ctx=2048 测的是每窗重读 512 槽历史再加 5 槽身体。",
           "", *["- "+s for s in heads], "",
           f"4B 若已缓存这段历史，只追加 5 槽，首 token p95 降到 {max(cache['4b']['cached_ttft_p95_ms']):.1f} ms（取两轮较慢值）。","",
           f"主测与复跑每 200 ms 的闭环累计按时提交 {sum(j['accepted'] for j in joints)}/{sum(j['requests'] for j in joints)}；相邻交叉对照另有 {sum(j['accepted'] for j in crossover)}/{sum(j['requests'] for j in crossover)}。{disposition}陈旧提交 {sum(j['stale_commits'] for j in joints+crossover)}。"
           f"绝对墙钟错期率覆盖 {min(j['metrics']['all']['wall_miss_fraction'] for j in joints):.2%}–{max(j['metrics']['all']['wall_miss_fraction'] for j in joints):.2%}，两款都不能承诺逐步 1 ms。"
           "可将二者交给 Track 4B 做认知评测；硬实时身体应移出这张共享 GPU 的截止路径。",
           "", "工程选择：以 2B 作为同卡软实时默认，保留更多显存；4B 作为认知对照，只有实测任务收益值得它增加的延迟和显存时再升级。若 1 ms 是硬截止，两款同卡方案都判 No-Go；缩小身体能减轻争用，但也改变了网络规模。", "",
           "## 工件与桥接验收","",
           f"Windows 11 专业版 22631，i7-11800H（8 核 / 16 线程），系统可见 RAM 31.58 GiB，RTX 3070 Laptop 8 GiB，驱动 616.92。PATH 初查无 llama-cli、llama-server、Ollama、nvcc，当前 Python 无 llama_cpp。隔离使用官方 ggml-org/llama.cpp {manifest['runtime']['tag']}（{manifest['runtime']['commit']}），CUDA 12.4；每个上下文 n_gpu_layers=99，Flash Attention，batch≤512、ubatch≤128。",
           "独立启动官方 CLI 与 server，各自在 2B 上 29/29 层 GPU 卸载并真实续写了 Paris；日志在每轮 runtime_smoke/。两个模型均为 Qwen3 后训练的混合思考/非思考款，不是 Base。以下词元序列和零文本前缀均不套聊天模板。",""]
    for k,t in tensor.items():
        m=manifest["models"][k]; q=bp[k]
        lines += [f"- **{k.upper()}**：[{m['repository']}]({m['url']})，revision `{m['revision']}`，文件 `{m['filename']}`，SHA-256 `{m['sha256']}`。"
                 f"文件 {t['file_bytes']:,} B = {t['n_tensors']} 个张量 {t['tensor_bytes']:,} B + 对齐后头 {t['header_aligned_bytes']:,} B + 张量间/末尾填充 {t['padding_bytes']:,} B。"
                 f"隐藏维 {t['hidden_dim']}，词表 {t['vocab_size']}，卸载 {q['offloaded_layers'][0]}/{q['offloaded_layers'][1]}。"
                 f"真实词表行与 token 路径全词表 max|Δlogit| {q['max_abs']:.6g}（复跑 {br[k]['max_abs']:.6g}）；末层 max|Δh| {q['hidden_max_abs']:.6g}，同一 top-1。"]
    lines+=["",f"两条路径同样按 3+2 槽切分时全词表误差也为零。若把一次 5 槽与分两次 3+2 的结果相比，2B / 4B 的最大绝对差为 {bp['2b']['mixed_vs_token_max_abs']:.3f} / {bp['4b']['mixed_vs_token_max_abs']:.3f}；Track 4B 做配对探针时应固定切分。",
            "接口与示例见共享目录 `BRIDGE.md`、`gguf_gpu_bridge.py`；`verify_bridge.py` 还验证随机浮点前缀改变输出、末层维度、指定序列 log-prob/PPL 和采样解码。模型保持冻结。此门验证能输进向量，不衡量向量的认知收益。","",
            "## 显存账本","",
            "两份文件虽同为 Q4_K_M，权重放置不同：1.7B 的输入词嵌入留在 CPU 映射中，输出头另有张量并在 GPU；4B 的词嵌入兼作输出头，CPU 映射之外，GPU 也持有一份。全层卸载指所有变换层和输出层，并不要求词表查行也在 GPU 上执行。","",
            f"16 种配置各启动独立 CUDA 推理进程，另一轮重新测量。KV 字节 = 槽 × 层 × KV 头 × (K维+V维) × 元素字节，FP16 用 2，Q8_0 每 32 个数用 34 字节。权重、KV、计算图取 GGML CUDA 分配器原始字节并与后端日志交叉检查。命名缓冲合计另加 SNN 预算 256 MiB；SNN 实际显式数组 {joints[0]['body_allocation_bytes']:,} B。CPU 映射的词表、锁页输出不计作显卡权重。",
            f"账本和同卡各组初始化前整卡 NVML 实得空闲 {v['min_startup_free']/M:,.0f}–{v['max_startup_free']/M:,.0f} MiB。在命名缓冲外，再扣掉 {v['overhead_envelope']/M:,.0f} MiB（本轮测到的最大额外消耗，含驱动、第二进程和桌面波动）。最后三列是保守的**预计余量 MiB**，≥512 才判能驻留；12/16 GiB 只外推容量，假设桌面占用不变，不外推速度。若改用前三轮记录的空闲低点 5,064 MiB，最重的 4B/4096/FP16 预计仍剩 {5064-max(row['accounted_bytes'] for row in v['rows'])/M-v['overhead_envelope']/M:,.0f} MiB。",
            "", "|模型 / KV|ctx|GPU 权重 B|KV B|图 B|含 SNN 合计 B|8 GiB|12 GiB|16 GiB|","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in v["rows"]:
        rem=row["projected_remaining_bytes"]
        cols="|".join(f"{z/M:,.0f} {'可' if z>=512*M else '否'}" for z in rem.values())
        lines.append(f"|{row['model']} / {row['kv']}|{row['ctx']}|{row['model_bytes']:,}|{row['kv_bytes']:,}|{row['graph_bytes']:,}|{row['accounted_bytes']:,}|{cols}|")
    ss=read(out/"audit_solo.json")["summary"]
    lines+=["","实测同卡驻留见下方 NVML 表。其余上下文的 256 MiB 共卡预算是账本推算；各配置的 LLM 本身均已加载并完成真实解码。","",*solo,"",*cache_text,"",co,"",
            "## 复跑与原始证据","",
            f"两个独立单跑轮次各 {ss['requests_by_pass']['primary']} / {ss['requests_by_pass']['replay']} 次请求，{ss['paired_cases']} 个配对场景；贪心序列不一致 {ss['inconsistent_greedy_cases']} 个，TTFT / TPOT 门槛跨轮翻转 {ss['ttft_gate_changed_cases']} / {ss['tpot_gate_changed_cases']} 个。独立脚本从原始 QPC、NVML 与 token 记录重算，各场景摘要通过核对。",
            "在本轨道目录执行 `python -B run_r4a.py` 会校验 SHA、重建张量账本、验桥、验证官方 CLI/server、逐配置加载、跑两个完整时序轮次及独立结果审计；新输出在带时间戳的目录。需要 64 位 Python 3.11+、NumPy、Windows NVIDIA 驱动（含 nvidia-smi）、本地 loopback 端口和已交付的共享运行时。保留现有目录布局：身体加载只读的 round2/a1_kernels.ptx 和 round3/coexec_gpu.py。要重取工件，运行 `python -B ../r4_shared/prepare_artifacts.py`（requests）。",
            "每轮含 14 组 × 10,000 个 tick/时间槽，另有 8 组 × 10,000 步相邻交叉对照。单跑原始请求、每 token 墙钟、NVML 时间序列、分配器字节和后端日志分别在 `primary/` 与 `replay/`；同卡子目录还含压缩逐 tick CSV、每窗 jobs、输入快照和 M4 见证。`tensor_audit.json` 列出全部张量，`vram_ledger.json`、`audit_solo.json` 和 `coexist_audit.json` 可机读。"]
    doc="\n".join(lines)+"\n"
    (out/"REPORT_R4A_HW.md").write_text(doc, encoding="utf-8")
    if out==HERE/"results":
        doc=doc.replace("](tail_latency.svg)","](results/tail_latency.svg)").replace(
            "](vram_coexist.svg)","](results/vram_coexist.svg)")
        (HERE/"REPORT_R4A_HW.md").write_text(doc+"\n[原始数据与逐步审计](results/) · [Track 4B 接口说明](../r4_shared/BRIDGE.md)\n",encoding="utf-8")
    print(out/"REPORT_R4A_HW.md")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    main(ap.parse_args().out.resolve())
