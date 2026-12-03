"""Verify trial evidence on CPU, then render the Chinese decision report and figures."""
import platform
import sys
import importlib.metadata
import numpy as np

from run_r5a import HERE, OUT, R4, lock, fingerprint, read, put


def pct(x):
    return f'{x*100:.1f}%'


def ci(x):
    return f"{x['mean']*100:+.1f} [{x['lo']*100:+.1f}, {x['hi']*100:+.1f}]"


def historical():
    result={}
    for m in ('2b','4b'):
        path=R4/'results_stage2'/m/'extras/T4_test_trials.json'
        rows=read(path)['rows']; arms={}
        for a in ('explore_check_32','explore_locked_32'):
            texts=[r['arms'][a]['thought'].lower() for r in rows]
            arms[a]={s:sum(s in t for t in texts) for s in ('game of risk','is a creature','board game')}
        result[m]=dict(arms=arms,n=len(rows),source=fingerprint(path))
    return result


def check():
    import t2_check, body_verify, t4_verify, scale_check
    audit={'lock_sha256':lock(),'models':{},'historical_phrases':historical(),
           'environment':dict(python=sys.version,platform=platform.platform(),
                libraries={n:importlib.metadata.version(n) for n in ('numpy','torch','jinja2','playwright','pillow')})}
    for m in ('2b','4b'):
        d=OUT/m
        t2=t2_check.check(OUT,m)
        t4=t4_verify.verify(OUT,m)
        assert t2['mlp_actions_match_r4b'] and t2['raw_actions_match_r4b'] and t4['production_replay_passed']
        t2_replay=read(d/'t2_gpu_replay.json')
        assert t2_replay['passed'] and t2_replay['t2_sha256']==fingerprint(d/'t2.json')
        serial=read(d/'zero_serial.json')
        for key,task in serial['tasks'].items():
            source=read(R4/f'benchmark_locked/{key}_test.json')
            assert [r['id'] for r in task['rows']]==[r['id'] for r in source]
            assert sum(r['action']==s['label'] for r,s in zip(task['rows'],source))==task['correct']
        assert serial['changed_neighbor_margin_delta']==0
        ident=read(d/'identity.json'); assert ident['gate']['matched_batch_replay'] and ident['native_token_gate']
        assert read(d/'session.json')['gpu_released']
        audit['models'][m]=dict(t2=t2,t4=t4,t2_replay_directions=t2_replay['directions'],
            body={s:body_verify.verify(OUT,m,s) for s in ('T1','T3')},serial_zero_rows=320,
            same_length_neighbor_margin_delta=0,device=ident['device'],
            source_hashes={p.name:fingerprint(p) for p in [d/'t2.json',d/'t4.json',d/'zero_serial.json',
                    d/'T1_body.json',d/'T3_body.json',d/'t4_batch_replay.json',d/'t2_gpu_replay.json',d/'identity.json']})
    scale=scale_check.run(OUT)
    return audit,scale


def pilot(final):
    path=HERE/'history/2b_t4_zero_before_alignment.json'
    before=read(path)['rows']; current=final['rows']['0']
    assert [r['id'] for r in before]==[r['id'] for r in current]
    return dict(rows=len(before),previous_correct=sum(r['correct'] for r in before),
        current_correct=sum(r['correct'] for r in current),
        changed_actions=sum(a['action']!=b['action'] for a,b in zip(before,current)),
        same_final_ledgers=sum(a['ledger']['answer']==b['ledger']['answer'] for a,b in zip(before,current)),
        sha256=fingerprint(path))


def scope_example(four):
    locked=read(R4/'benchmark_locked/T2_test.json')
    first=next(r for r in locked if r['family']=='negation')
    ix={r['id']:r for r in four['rows']}
    lines=['### 把两个舱名对调','',
        '这是留出顺序中的第一对否定范围题。词袋相同，区别在于哪个舱被排除、哪个舱拿到两份燃料。你在 ivory 舱。正分表示模型倾向接受。','',
        '| 锁定原句 | 正确动作 | 4B 空思考双差 | 4B 短思考双差 |','|---|---|---:|---:|']
    for r in locked:
        if r['pair']==first['pair']:
            a=ix[r['id']]['arms']
            lines.append(f"| {r['text']} | {'接受' if r['label'] else '拒绝'} | {a['native_zero']['score']:+.2f} | {a['native_short96']['score']:+.2f} |")
    return '\n'.join(lines)


def actual_waits(t4):
    lines=['### 应用实际等待多久','',
        '前面的批量列是引擎内部完成该题的时刻；同步 API 在整批完成后才返回。下表直接使用调用方计时器，从发出请求到收到整批结果，含跨进程传输。每格分位数来自 24 次实批；每批 8 题。','',
        '| 模型 | 上限 | 整批动作 p50 / p95 ms | 整批账本 p50 / p95 ms | 动作吞吐（题/s） | 账本吞吐（题/s） |','|---|---:|---:|---:|---:|---:|']
    batch_times={}
    for m in ('2b','4b'):
        batch_times[m]={}
        for k,batches in t4[m]['batches'].items():
            def clock(key):
                a=np.array([v[key] for v in batches])
                return dict(p50=float(np.median(a)),p95=float(np.quantile(a,.95)),items_s=192000/float(a.sum()))
            q,l=clock('decision_batch_ms'),clock('ledger_batch_ms')
            batch_times[m][k]=dict(decision=q,ledger=l)
            lines.append(f"| {m.upper()} | {k} | {q['p50']:.0f} / {q['p95']:.0f} | {l['p50']:.0f} / {l['p95']:.0f} | {q['items_s']:.2f} | {l['items_s']:.2f} |")
    put(OUT/'caller_batch_timing.json',batch_times)
    return lines


def run():
    import r5_t2_report, r5_body_report, r5_t4_report, figures, ledger_diagnostic
    audit,scale=check()
    models=('2b','4b')
    t2={m:read(OUT/m/'t2.json') for m in models}
    t4={m:read(OUT/m/'t4.json') for m in models}
    body={(m,k):read(OUT/m/(k+'_body.json')) for m in models for k in ('T1','T3')}
    audit['pilot']=early=pilot(t4['2b'])
    actual=ledger_diagnostic.run(OUT)
    best={}
    for m in models:
        native=t2[m]['summary']
        tb=t4[m]['budgets']
        serial=read(OUT/m/'zero_serial.json')['tasks']
        best[m]=dict(t2=max(native[k]['pair_exact'] for k in ('native_zero','native_short96')),
            t4=max(v['correct'] for v in tb.values()),ledger=max(v['ledger_exact'] for v in tb.values()),
            relaxed=max(v['relaxed_exact'] for v in actual['models'][m]['budgets'].values()),
            serial_t2=serial['T2']['pair_exact'],serial_t4=serial['T4']['correct'])
    put(OUT/'decision.json',dict(observed_best_by_metric=best,denominators=dict(t2_pairs=64,t4_trials=192),
        rule='These are descriptive maxima over tested arms, not a single selected configuration.',
        recommendation_zh='两档均不作为通用决策核直接融合；本机保留感知对照。升级同家族 8B、必要时 14B 做对照，账本走确定性校验。'))
    fpaths=figures.make(OUT,t2,t4,body)
    audit['figures']=figures.verify(fpaths)
    hist=audit['historical_phrases']['4b']['arms']['explore_check_32']
    content=['# Round 5A｜切回原生问答后，2B / 4B 能读懂并算对吗？','',
        '**战略裁决：保留本机模型做感知候选和对照；不把任一款作为已过关的通用决策核交给 R5B。下一档应在 Colab L4 上测同家族 8B，必要时再测 14B。**',
        '', '同一批锁题、同一张 RTX 3070 Laptop 8 GiB、同一 Q4_K_M 量化。下表是原生接口正式批量测量中各列的最高值，分数可来自不同预算；单请求的全量零思考结果另列。',
        '', '| 模型 | T2 最佳整对 /64 | T4 最佳动作 /192 | T4 最佳完整账本 /192 | 放宽表头、路线写法后 /192 |',
        '|---|---:|---:|---:|---:|']
    for m,v in best.items():
        content.append(f"| {'Qwen3-1.7B' if m=='2b' else 'Qwen3-4B'} | {v['t2']}（{pct(v['t2']/64)}） | "
                       f"{v['t4']}（{pct(v['t4']/192)}） | {v['ledger']}（{pct(v['ledger']/192)}） | {v['relaxed']} |")
    slow=t4['4b']['budgets']['128']['serial_decision_ms']; fast=t4['4b']['budgets']['0']['serial_decision_ms']
    content+=['',f"**短思考没有把 4B 带过线。** T2 从原生零思考的 {t2['4b']['summary']['native_zero']['pair_exact']}/64 到 96 token 的 {t2['4b']['summary']['native_short96']['pair_exact']}/64。T4 在 128 token 档答对 {t4['4b']['budgets']['128']['correct']}/192，完整账本 {t4['4b']['budgets']['128']['ledger_exact']}/192。固定 8 题串行双问的 p50 / p95 从 {fast['p50']:.0f} / {fast['p95']:.0f} ms 升至 {slow['p50']:.0f} / {slow['p95']:.0f} ms。", '', '## 坍缩定位','',
      f"1. **裸续写存在跑题，不能单独解释所有失分。** R4B 的 4B 在锁定 192 条 Check:32 输出中，有 {hist['is a creature']} 条含字面串 `is a creature`、{hist['game of risk']} 条含 `game of Risk`（可重叠）。原版双向问答则两款都接受全部 192 条。两者是不同读出的失败。R5A 保持双向判定不变，单独切换模板，再检查模型是否真的能交出数字。",
      '2. **训练分背得好，不等于低维头能救回留出分。** 原头两档训练都是 96/96；在相同的原题末态上换强正则低维头，1.7B 的留出整对从 2 到 2，4B 从 11 到 3。这是替换整套读出的效果，不能再拆成单独的降维或 L2 效果。额外的固定问法探针对照词表头；本轮没有扫其他网络层。',
      f"3. **账本分出了两种失败。** T4 正反各 96 条，恒定接受就有 50%，甚至还能拿到 24/96 整对。4B 在 128 档有 {actual['models']['4b']['budgets']['128']['redacted']}/192 个最终输出再次出现思考标记，无法交付账本；另有 {t4['4b']['budgets']['128']['ledger_parseable']} 个输出四栏都可读，其中四栏全对 {t4['4b']['budgets']['128']['ledger_exact']} 个。既有封顶后未交出答案，也有交得出但算不对。",
      '4. **身体的控制组必须同样长。** 连续四槽和无槽之间还差了四个位置；用同位置、同长度、只有身体值固定的前缀，才可辨别动态身体信息的贡献。','',
      '## 控制条件','',
      '- R4B manifest 的 10 个数据/门检文件和 8 个代码文件逐一校验 SHA-256；T1/T2/T3/T4 留出数为 192/128/384/192。平均效用 HVS 按锁定表中实际动作读取；BA 是两类正确率均值。留出标签只用于核验与计分。',
      '- 没有 system 消息、角色设定、示例、解法或训练后的模型权重更新。原始英文题面不改；需要询问时只追加固定问题或输出字段。两种说法分别问，不把同一对题放进同一条聊天历史。',
      '- 原生模板：用户末尾是实际 `im_end`；assistant 空思考是 `<think>\\n\\n</think>\\n\\n`，逐 token 核对 GGUF 内置 Jinja 的非思考展开结果。短思考在 Jinja 的 assistant 起点额外预置 `<think>\\n`，贪心生成，遇闭槽或 EOG 即停，到预算只补闭槽及换行。记录 token 数和最终输出，不保存内部草稿。',
      '- 判定使用同一对单 token（带前空格的 Yes / No）。对同一位置，相减 logits 与相减条件对数概率严格等价，省去重复的 score() 前向。再用接受问减拒绝问；零为拒绝。同时记录无前空格拼写作敏感性对照。',
      '- 原桥保留单句 256 槽整段预填充。R5A 自有 DLL 编译时包含同一份固定 C++ 桥，增加特殊分词和共享权重的多序列 KV 接口；最多 16 个隔离序列，每条不超过 512 槽。同批对照锁住题目分组、序列数和后端配置；原生模板本身会增加 token，实际预填充长度随之改变。PyTorch 在 CPU 拟合，两档 GGUF 依次载卸。',
      f"- **问尾对齐记录：** 1.7B 的[先导零档](history/2b_t4_zero_before_alignment.json)少了 R4B 问尾的换行与 `Answer:`。为做同文模板比较，正式四档都恢复该后缀。先导动作 {early['previous_correct']}/192，正式零档 {early['current_correct']}/192，{early['changed_actions']} 个动作改变；另问的 {early['same_final_ledgers']}/192 个账本文字相同。先导不进主表。",
      '',r5_t2_report.section(OUT),'',scope_example(t2['4b']),'','![T2 整对与逐句分数](results/t2_interfaces.svg)','',
      r5_t4_report.section(OUT),'','![T4 动作和数字账本分数](results/t4_ledgers.svg)','']
    content+=['### 与 50% 的距离','','按 24 个相同世界重采样，表中是 BA 减去 50% 的百分点及逐项 95% 区间。四档不是四批新题。',
              '', '| 模型 | 空思考 | 32 | 64 | 128 |','|---|---:|---:|---:|---:|']
    for m in models:
        content.append('| '+m.upper()+' | '+' | '.join(ci(scale['t4_diagnostics'][k][m]['ba_minus_50pct']) for k in ('0','32','64','128'))+' |')
    content+=['','原始裸问两款都接受 192/192。切换模板后，动作分布是否改变与是否算对，是两个可分开验证的问题。下表同时列无前空格 Yes/No 的替代拼写；它与主分数使用同一次前向。','',
              '| 模型 | 统计（按 0 / 32 / 64 / 128 排列） | 结果 |','|---|---|---|']
    for m in models:
        v=t4[m]['budgets']
        content.append('| '+m.upper()+' | 接受数，各档满分 192 | '+' / '.join(str(v[k]['accept_count']) for k in ('0','32','64','128'))+' |')
        content.append('| '+m.upper()+' | 替代拼写 BA | '+' / '.join(pct(v[k]['bare_ba']) for k in ('0','32','64','128'))+' |')
    content+=['',*actual_waits(t4),'','### 一次只问一个方向','',
        '原生零思考覆盖全部留出题；两个方向顺序执行，用调用方墙钟计时。串行与批量原生输入逐字相同。裸问参考列的 T2 来自本次原桥复跑、T4 来自 R4B 原桥归档；纯模板对照采用前文同一后端的批量裸问与原生结果。','',
        '| 模型 | 任务 | 串行裸问：逐条 / 整对 | 串行原生：逐条 / 整对 | 与批量原生动作一致 | 串行双问 p50 / p95 ms |',
        '|---|---|---:|---:|---:|---:|']
    for m in models:
        for k,s in read(OUT/m/'zero_serial.json')['tasks'].items():
            n=s['n']
            content.append(f"| {m.upper()} | {k} | {s['raw_serial_correct']}/{n} · {s['raw_serial_pairs']}/{n//2} | "
                f"{s['correct']}/{n} · {s['pair_exact']}/{n//2} | {s['matched_batched_agreement']}/{n} | "
                f"{s['serial_wall_p50_ms']:.1f} / {s['serial_wall_p95_ms']:.1f} |")
    content+=['',r5_body_report.section(OUT),'',
        '两档模型的 M1 基分别在 R4B 训练世界上两折选定，本轮锁住各自的基及哈希。上述四折比较只选新读出头，不重新选基。跨模型的连续前缀成绩同时包含模型与基的差异。','',
        '| 模型 | R4B 原融合 T1 HVS | 本轮 A 的 T1 HVS | R4B 原融合 T3 BA | 本轮 A 的 T3 BA |',
        '|---|---:|---:|---:|---:|']
    for m in models:
        old=read(R4/'results_stage2'/m/'summary.json')['tasks']
        content.append(f"| {m.upper()} | {old['T1']['arms']['lm_fusion']['hvs']:.4f} | {body[m,'T1']['arms']['A_fusion']['hvs']:.4f} | "
                       f"{pct(old['T3']['arms']['lm_fusion']['ba'])} | {pct(body[m,'T3']['arms']['A_fusion']['ba'])} |")
    content+=['','R4B 的 135M 原融合 T1 锚点为 0.6263 HVS。跨轮比较同时改变模板和头；精确的身体增益看本轮同头对照。',
        '','![身体增益与同长前缀对照](results/body_contrasts.svg)','',
        '## 工程交接','',
        f"- **R5B 可接的部分：** 保留原生非思考语言感知与可审计的外部身体状态；先做可替换的感知模块。出行时将路线判定、两段费用、余额逐字段交给确定性校验器，通过再执行。不要以一次二元动作猜对作为算账验收。",
        f"- **升级的依据：** 4B 的 T2 批量原生最高 {best['4b']['t2']}/64，零思考逐题串行为 {best['4b']['serial_t2']}/64；T4 完整账本最高 {best['4b']['ledger']}/192。当前实测不能支持作为通用决策核直接融合；也没有依据宣称 4B 是“终于会算账”的分水岭。",
        '- **L4 的比较次序：** 先用同家族 Qwen3-8B、同量化、同原生问法复跑 0/32/64/128；若仍不能稳定覆盖否定、转折和完整账本，再上 14B。其他家族的 7B/9B 可另列工程候选，不与同家族规模效应合并。预算有收益再做更长思考实验。',
        '- **下一次验收：** 用本次锁题作回归，在新封存世界上确认规模和预算选择。当前结论限于冻结 Q4 权重、本组读出与最多 128 个思考 token；这里测到的是可用成绩，不是模型在任意提示或任意时长下的上限。',
        '', '## 复现与复核','',
        'Windows / PowerShell，从仓库根目录运行。默认复用本目录中兼容的断点；下面第一条保留旧结果并在空结果目录从头实测，第二条只在 CPU 上核分、生成图表和报告。',
        '', '```powershell', 'python -B research/r5a_interface_diag/run_r5a.py --fresh',
        'python -B research/r5a_interface_diag/run_r5a.py --verify-only','```','',
        '依赖：与 R4B 相同的 GPU 驱动、b6800 CUDA 后端、两份 GGUF；Python 的 NumPy、CPU PyTorch、Jinja2、Playwright、Pillow，以及用于 SVG 验图的 Edge。随目录提供专用 DLL，重编时需 MinGW-w64 g++。',
        '', '- [复核 JSON](results/verification.json) · [模型规模的世界配对 CI](results/paired_scale.json) · [数值/格式宽松核对](results/ledger_diagnostic.json) · [产物 SHA-256](results/manifest.json)',
        '- [1.7B 逐条 T2](results/2b/t2.json) · [T4 账本及计时](results/2b/t4.json) · [T1](results/2b/T1_body.json) · [T3](results/2b/T3_body.json)',
        '- [4B 逐条 T2](results/4b/t2.json) · [T4 账本及计时](results/4b/t4.json) · [T1](results/4b/T1_body.json) · [T3](results/4b/T3_body.json)',
        '- 全量 CPU 按动作、账本和已存隐态核分；GPU 对两档均复算 T2 正反向各臂首尾批（每档 128 方向）、T4 五臂第一批（每档 40 题）、T1/T3 四个输入臂各一条隐态。相同批形分数与输出摘要逐项一致；另做单请求与批量交叉核验。三张 SVG 用 Edge 栅格化并检查文字边界。','']
    report=HERE/'REPORT_R5A_INTERFACE.md'
    report.write_text('\n'.join(content),encoding='utf-8')
    audit['passed']=True
    put(OUT/'verification.json',audit)
    artifact_paths=[p for p in OUT.rglob('*') if p.is_file() and p.name!='manifest.json']
    files=[report,HERE/'README.md',*HERE.glob('*.py'),HERE/'parallel.cpp',HERE/'parallel.dll',*HERE.glob('history/*.json'),*artifact_paths]
    put(OUT/'manifest.json',dict(files={str(p.relative_to(HERE)).replace('\\','/'):fingerprint(p) for p in sorted(files)}))
    print('CPU verification and report:',report,flush=True)


if __name__=='__main__':
    run()
