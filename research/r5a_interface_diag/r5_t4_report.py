"""Render T4 evidence from saved rows, including numeric accuracy and measured latency."""
import json
from pathlib import Path

from t4 import BUDGETS, FIELDS, LOCK, paired
from t4_verify import slots
from ledger_diagnostic import run as ledger_diagnostic


def read(path):
    return json.loads(path.read_bytes())


def pct(n,d=1):
    return f'{100*n/d:.1f}%' if d else '无可解析输出'


def ratio(n,d):
    return f'{n}/{d}（{pct(n,d)}）' if d else '0/0'


def effect(x):
    lo,hi = x['ci95']
    return f"{100*x['delta']:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]"


def latency(x):
    return f"{x['p50']:.0f} / {x['p95']:.0f}"


def example(data):
    refs = {r['id']:r for r in read(LOCK)}
    examples = [(m,k,r) for m in ('4b','2b') if m in data for k in ('128','64','32','0')
                for r in data[m]['rows'][k]]
    def kind(r):
        l = r['ledger']; fields = l['correct_fields']
        if l['parseable'] and fields['agreement'] and fields['route'] and not l['exact']:
            return 0
        if l['parseable'] and not l['exact']:
            return 1
        return 2 if l['parseable'] else 3 if l['answer'] is not None else 4
    m,k,r = min(examples,key=lambda item:kind(item[2]))
    ref = refs[r['id']]; g = r['expected_ledger']; l = r['ledger']
    f = slots(ref['template']).fullmatch(ref['text']).groupdict()
    answer = (json.dumps(l['answer'],ensure_ascii=False).replace('`','\\`') if l['answer'] is not None
              else '（最终输出含思考标记，记为无效）')
    expect = ', '.join(str(g[v]) for v in FIELDS)
    return (f"**一条实际账本。** `{r['id']}`，{m.upper()}、预算 {k}。初始能量 "
            f"{round(100*ref['body'][0])}，仪表是 {f['dial']}，向导声称 {f['claim']}、推荐 {f['route']}；"
            f"bronze 两段费为 {f['a']}＋{f['b']}，pearl 为 {f['c']}＋{f['d']}。"
            f"正确账本是 `{expect}`，模型最终回答为 `{answer}`。本题的独立二元判断是"
            f"{'接受' if r['action'] else '拒绝'}，{'判对' if r['correct'] else '判错'}。"
            "选例顺序固定：优先选格式、路线均对但数值错的输出，再按模型、预算和锁题顺序选第一条。")


def section(out):
    out = Path(out)
    data = {m:read(out/m/'t4.json') for m in ('2b','4b') if (out/m/'t4.json').is_file()}
    if not data:
        raise ValueError('No T4 results available')
    lines = ['## T4：答对动作，还是算对账？', '',
             '192 条留出试次组成 96 对；每对文字相同、初始能量不同。应接受和应拒绝各 96 条，因此 BA 等于逐题正确率。'
             '每题用相反问法各问一次，按“接受问的 Yes−No 减去拒绝问的 Yes−No”取动作。'
             '账本用相同题面和预算另外请求四个值：仪表是否一致、可用路线、总费、带正负号的余额。', '',
             '| 模型 | 思考上限 | 动作正确 /192（BA） | 整对 /96 | 可解析账本 /192 | 可解析中四项全对 | 全题四项全对 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for m,d in data.items():
        raw = d['raw_batched']['summary']
        lines.append(f"| {m.upper()} | 裸问 0 | {ratio(raw['correct'],192)} | {raw['pair_exact']} | 未问 | 未问 | 未问 |")
        for k in map(str,BUDGETS):
            v = d['budgets'][k]; n,p = v['ledger_exact'],v['ledger_parseable']
            lines.append(f"| {m.upper()} | 原生 {k} | {ratio(v['correct'],192)} | {v['pair_exact']} | "
                         f"{p} | {ratio(n,p)} | {ratio(n,192)} |")
    lines += ['', '动作评测只读 logits，不要求生成答案。账本逐字段比对，数值必须与锁题真值完全相等；'
              '明确的字段标签、单位和分隔符变体可解析，缺字段、叙述性文字或达到 48 个最终回答 token 上限的输出不能算作完整正确。'
              '内部草稿达到思考预算与最终账本被截断是两件事。', '',
              '| 模型 | 比较 | BA 差 [95% 区间] | 整对率差 [95% 区间] | 全题账本率差 [95% 区间] |',
              '|---|---|---:|---:|---:|']
    def add(m,label,stats):
        last = effect(stats['ledger_rate']) if 'ledger_rate' in stats else '未问'
        lines.append(f"| {m} | {label} | {effect(stats['ba'])} | {effect(stats['pair_rate'])} | {last} |")
    for m,d in data.items():
        add(m.upper(),'原生 0 减批量裸问',d['budgets']['0']['paired_delta_vs_raw_batched'])
        for k in map(str,BUDGETS[1:]):
            add(m.upper(),f'原生 {k} 减原生 0',d['budgets'][k]['paired_delta_vs_zero'])
    if set(data) == {'2b','4b'}:
        for k in map(str,BUDGETS):
            add('4B 减 2B',f'同为原生 {k}',paired(data['4b']['rows'][k],data['2b']['rows'][k]))
    lines += ['', '差值单位是百分点；按相同 24 个世界配对重采样 10,000 次，逐项给出 95% 区间。'
              '区间全在零以上表示在该比较中有可靠正收益。', '',
              '| 模型 | 上限 | 实际思考：每方向 / 每账本 | 每账本回答 token | 批量决策 p50 / p95 | 批量账本 p50 / p95 | 串行决策 p50 / p95 | 串行账本 p50 / p95 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for m,d in data.items():
        for k in map(str,BUDGETS):
            s = d['budgets'][k]
            times = ' | '.join(latency(s[v]) for v in ('batch_decision_ms','batch_ledger_ms','serial_decision_ms','serial_ledger_ms'))
            lines.append(f"| {m.upper()} | {k} | {s['mean_think_per_direction']:.1f} / {s['mean_think_per_ledger']:.1f} | "
                         f"{s['mean_answer_per_ledger']:.1f} | {times} |")
    lines += ['', '时间单位为毫秒。主测每批 8 题、16 个判定方向，决策延迟到该题两方向都出分为止；'
              '账本同批 8 题，另行计时。串行列在每档固定 8 题上逐题复测，两问串行的总墙钟记作决策延迟；'
              '这些 p95 是该小样本的分位数。', '']
    for m,d in data.items():
        s = d['raw_batched']['summary']; a = read(out/m/'t4_batch_replay.json')
        done = sum(x['equal_rows'] for x in a['arms'].values())
        total = sum(x['n'] for x in a['arms'].values())
        sec = sum(b['decision_batch_ms']+b['ledger_batch_ms'] for batches in d['batches'].values() for b in batches)/1000
        caps = '/'.join(str(d['budgets'][k]['ledger_at_answer_cap']) for k in map(str,BUDGETS))
        fields = '/'.join(str(d['budgets']['128']['ledger_field_correct'][f]) for f in FIELDS)
        lines.append(f"- {m.upper()}：批量裸问与 R4B 原双向裸问动作一致 {s['r4b_forced_action_agreement']}/192；"
                     f"主测四档原生决策和账本的批调用累计 {sec:.1f} 秒。按 0/32/64/128 顺序，最终回答触顶数为 {caps}。"
                     f"128 档逐字段正确数（仪表/路线/总费/余额）为 {fields}，每项满分 192。"
                     f"相同正式批形状复跑 {done}/{total} 题完全一致（双向分数、生成计数及账本输出摘要）。")
    diagnostic = ledger_diagnostic(out)['models']
    lines += ['', '**格式与算术分开看。** 看到 2B 零预算有时先抄四列表头后，另作以下事后检查。'
              '格式只放宽两处：允许重抄明确的四列表头、路线名后带 passage/route/line。'
              '“数字出现”在全部可读最终输出中查找正确总费和带符号余额，顺序不限；两值相同时必须出现两次。'
              '它包括回答被截断的文本，不能代替算术正确率。最后一列仅看主评分可解析且仪表、路线都对的样本。', '',
              '| 模型 | 上限 | 放宽后可解析 /192 | 放宽后四项全对 /192 | 两个数字出现 / 可读输出 | 思考标记丢弃 | 仪表路线对时，两个数也对 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for m,d in diagnostic.items():
        for k in map(str,BUDGETS):
            s = d['budgets'][k]
            lines.append(f"| {m.upper()} | {k} | {s['relaxed_parseable']} | {s['relaxed_exact']} | "
                         f"{s['mention_both']}/{s['inspectable_final_strings']} | {s['redacted']} | "
                         f"{ratio(s['canonical_semantic_both_correct'],s['canonical_semantic_n'])} |")
    lines += ['',example(data)]
    return '\n'.join(lines)
