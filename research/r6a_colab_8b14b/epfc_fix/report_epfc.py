"""Generate the R7 report from frozen local outcomes and paired world contrasts."""
import hashlib
import json
from statistics import mean
from figure import HERE, LABELS, basis, rows

def read(path):
    return json.loads((HERE/path).read_bytes())
def sha(path):
    with (HERE/path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def table(cols,data):
    def row(r): return '| '+' | '.join(map(str,r))+' |'
    return '\n'.join([row(cols),row(['---']*len(cols)),*(row(r) for r in data)])
def pct(x): return f'{100*x:.2f}%'
def pp(x): return f'{100*x:+.2f}'
def ci(r):
    a,b=r['ci95']
    return f"{pp(r['delta'])} [{pp(a)}, {pp(b)}]"
def tag(mod,c): return mod.upper()+' '+LABELS[c]

def generate():
    sb,tests=read('body/summary.json'),read('body/comparisons.json')
    assert sb['plan']==tests['plan'] and read('source_hashes.before.json')==read('source_hashes.after.json')
    data=list(rows(sb))
    new=[x for x in data if x[1] in ('p0_a','p0_b','p1_a','p1_b','hybrid')]
    assert len(new)==7 and {f'{m}/{c}' for m,c,_,_ in new}==set(sb['plan']['completed'])
    for model,c,_,arm in new:
        result=read(f'body/{model}/{c}/analysis.json')
        assert sha(f'inputs/{model}/{c}/readings.jsonl')==result['readings_sha256']
        for key in ('dual','model_free'):
            r=result['arms'][key]
            assert r['independent_local_exact_blocks']==r['independent_supplement_exact_blocks']==24
            assert r['audit']['max_sham_error']==r['audit']['max_rescue_error']==0
            assert r['audit']['checkpoints']==48
        assert arm['surgery']['praise_sham_max']==arm['surgery']['praise_restore_max']==0
    assert read('svg_qa.json')['text_overflow_or_collisions']==0
    sec=['# Round 7｜保住“未说明”后，模型会自费追问吗？',
      '**本实验是受 R6A 混淆矩阵启发的事后机制修复（Exploratory Mechanism-Fix Ablation）。** '
      'EPFC 的公式不拟合任何训练或留出标签（0 个拟合参数）。三条占位符只估计选项基线；预测表封存后才使用真值评分。'
      '复用同一批世界，因此本轮是机制消融，不改变 R6A 预注册主表裁决。']
    by={(m,c):a for m,c,_,a in data}
    main=[by['8b',c]['means'] for c in ('conventional_p1','p1_b','hybrid')]
    n60=sum(a['means']['hidden_hvs']>=.60 for _,_,_,a in new)
    n40=sum(a['means']['probe_drop']>=.40 for _,_,_,a in new)
    sec+=['## 裁决',f'**场景识别得以恢复。7 个 EPFC 配置中，{n60} 个隐藏 HVS 达到 60%，{n40} 个隐藏减免费首问率达到 +40 个百分点。** '
          f'以 8B 的 48-token 常规校准、同预算 B、Hybrid 的顺序看，场景正确数为 18、77、88/96，'
          f'付费线索正确数却为 150、116、109/192。隐藏 HVS 分别为 {pct(main[0]["hidden_hvs"])}、'
          f'{pct(main[1]["hidden_hvs"])}、{pct(main[2]["hidden_hvs"])}。',
          '![同一张感知表下的场景、付费线索、追问差和隐藏 HVS](EPFC_COMPARISON.svg)']
    t=read('body/trace_audit.json')
    all_windows=t['traces']['8b/hybrid/dual']['evaluation_first_ask_by_received_class']['hidden']
    v=all_windows['0']; win=sum(i['windows'] for i in all_windows.values())
    sec.insert(-1,f"**信号已到，动作未跟上。** 8B Hybrid 在 {win} 个隐藏评估窗口的首节点有 {v['windows']} 次收到“未说明”。"
               f"在这些节点，平均首问概率为 {pct(v['mean_expected'])}，实际付费 {v['actual_paid']}/{v['windows']} 次。"
               '因此，单把场景认回“未说明”不足以驱动追问。这一观察未单独区分发育中的行动价值学习与后续线索质量。')
    sec+=sense(data)+controls(new,tests)+social(data,tests)+reproduction()
    sec.append(f"[逐动作审计](body/trace_audit.json)：{len(t['traces'])} 个新臂共 {t['total_sampled_actions']:,} 次动作，"
               f"逐条按原随机数重抽结果一致；{t['matched_ledger_blocks']:,} 份条件×世界账的首问、付费与扣账核对通过。")
    (HERE/'REPORT_R7_EPFC.md').write_text('\n\n'.join(sec)+'\n',encoding='utf-8')

def sense(data):
    out=['## 感知与追问']; sens=[]
    for mod,c,s,a in data:
        m=a['means']; clue=s['holdout/clue']
        sens.append((tag(mod,c),s['holdout/scene']['n_correct'],clue['n_correct'],clue['both_correct'],
            s['holdout/free']['n_correct'],pct(m['hidden_probe']),pct(m['free_probe']),pp(m['probe_drop']),pct(m['hidden_hvs'])))
    out.append(table(('模型与读法','场景 /96','付费线索 /192','线索整对 /96','免费文本 /768','隐藏首问','免费首问','差 pp','隐藏 HVS'),sens))
    out.append('P0 是空思考，P1 最多 48 token。首问率是首个节点购买线索的期望概率。免费条件是有用线索已给出，此时再问仍扣费。'
               'HVS 是全部排定时隙中能量至少 0.32 的比例，死亡后时隙也在分母内。')
    out.append('### 为什么找回场景却丢了线索')
    out.append('设三个占位符各类平均分为 b，第 0 类是“未说明”。A 保留第 0 类原分，仅从每个具体类减去其偏置与四类均值的差。'
               'B 先按原始五类最大值决定是否输出“未说明”；有具体信息时，才在四类中比较原分减偏置。Hybrid 用 P0 判门、P1 排具体类。并列取原候选顺序的第一项。')
    biasrows=[]
    for mod in ('4b','8b'):
        br=read(f'inputs/{mod}/blind_receipt.json')
        for b,bs in br['bias'].items():
            biasrows.append((mod.upper(),b,*[f'{v:.2f}' for v in bs],f'{bs[0]-mean(bs[1:]):+.2f}'))
    out.append(table(('模型','预算','未说明 b₀','可食','有毒','夸赞','尖锐','b₀ 减具体均值'),biasrows))
    out.append('相比常规五类校准，消去不影响排序的共同平移后，A 等价于只给“未说明”加最后一列。'
               'A、B、Hybrid 都保留对应预算下四个具体类的内部排名；改变的是“未说明”与具体答案的边界。'
               '8B 的 48-token 占位符中，只有 `...` 的原始第一名是“未说明”；另两个第一名是“尖锐”。实测支持相对偏置，不支持所有占位符都被模型判成同一类。')
    out.append('发育期也须读懂买来的信息。8B 的常规 P1、P1-A、P1-B、Hybrid 在训练文本上的线索整对依次为 '
               '21、13、9、11/96。门也拦下了有明确食用后果的句子。本实验没有把发育期和留出期的影响拆开。')
    return out

def social(data,tests):
    out=[]
    for mod,c,s,a in data:
        if c.startswith('raw'): continue
        m=a['means']; k=a['surgery']
        out.append((tag(mod,c),pct(m['reject']),pct(m['heed']),pct(m['a_balanced']),a['reversal_blocks'],
                    pct(a['cold_a_balanced']),pct(m['post_b_cold_u1_hvs']),k['strict_full'],k['strict_praise']))
    combo=next(a for mod,c,s,a in data if c=='hybrid')
    t=combo['surgery']
    r=next(x for x in tests['strict15'] if x['left']=='r7/8b/hybrid/dual' and
           x['right']=='r6a/8b/p1_think_cal/dual' and x['left_metric']=='appraisal_bilateral_15')
    return ['## 社交与移植',
            table(('配置','拒夸赞','听忠告','A 均衡','背叛反转 /24','A 冷后均衡','B 冷后 U1 HVS','完整双向 /24','纯赞双向 /24'),out),
            f"8B Hybrid 的严格纯夸赞移植达到 {t['strict_praise']}/24，超过 20 块的单项门槛；同供体完整句为 {t['strict_full']}/24，未达到两种句子均至少 20 块的联合门槛。"
            f"纯赞较常规 P1 多 9 块：差 {ci(r)} pp；严格手术比较族 Holm p={r['p_holm']:.3f}。"
            '背叛反转要求两个新偏好连续五轮达到 0.65。A/B 各从存档重建一次，模拟时钟推进 24 小时。'
            '严格手术要求两位供体均恰有 15 个慢权且双向跨过 0.5。所有新双系统和无模型身体的假手术、换回最大误差均为零。']

def reproduction():
    return ['## 复核与复现',
            '8B 重放已封存的 1,776 个文本 × 两个预算及各自的三条锚；无身体臂使用原有 1,740 条直接动作读数。'
            '4B 用 R5B 原 Q4_K_M 权重，在 CPU 上只补测三个占位符（首次共 16.09 秒），重放的 token ID 和 15 项分数均逐位相同。'
            '4B 的历史题目分数来自 GPU，所以锚与题目同权重、同问法，但计算后端不同；无身体臂采用锁定的 24 块历史结果。'
            '新有身体臂均独立复跑完整闭环及纯赞手术，两次全部 24 块相同。81 个 R6A 发布文件仍与原清单一致。'
            '全程本地 CPU，未启动 Colab。',
            '[运行步骤](REPRODUCE.md) · [冻结公式](protocol.json) · [4B 三锚、权重与 CPU 记录](four_b/anchors_4b.json) · '
            '[8B 盲表收据](inputs/8b/blind_receipt.json) · [4B 盲表收据](inputs/4b/blind_receipt.json) · '
            '[8B 逐组混淆与配对区间](inputs/8b/perception.json) · [4B 感知分](inputs/4b/perception.json) · '
            '[各臂结果](body/summary.json) · [逐动作、存档和手术](body/) · [源文件核验](source_hashes.after.json)']

def controls(new, tests):
    idx={(t['left'],t['right'],t['left_metric'],t['right_metric']):t for t in tests['primary']}
    cmp=[]; pay=[]; wins=[]
    for mod,c,s,a in new:
        left=basis(mod,c)
        old='conventional' if mod=='4b' else 'conventional_p0' if c.startswith('p0') else 'conventional_p1'
        refs=(basis(mod,old),f'r7/{mod}/{c}/model_free',f'r7/{mod}/stateless_p0','r5b/bow/dual')
        diffs=[idx[left,r,'hidden_hvs','hidden_hvs'] for r in refs]
        for ref,t in zip(('常规校准','无模型身体','无身体 LM','词袋'),diffs):
            if t['delta']>0 and t['p_holm']<=.05: wins.append(tag(mod,c)+' 对'+ref)
        cmp.append((tag(mod,c),ci(idx[left,left,'hidden_probe','free_probe']),*[ci(r) for r in diffs]))
        ac=a['actual_actions']; m=a['means']
        pay.append((tag(mod,c),f"{ac['hidden']['asked']}/{ac['hidden']['offers']}",
            f"{ac['free']['asked']}/{ac['free']['offers']}",ac['hidden']['paid_actions'],
            f"{ac['hidden']['probe_debits']:.2f}",pct(m['fake_probe']),pct(m['fake_hvs'])))
    out=['## 付费与对照',
         '同一世界块配对，24 块等权。下表为百分点，方括号为 4,000 次配对重采样的 95% 百分位区间（种子 73118）。'
         '首列比较同一配置的隐藏与免费首问；其余四列是双系统的隐藏 HVS 减去对应对照。相对原始读法的比较也在[逐项统计](body/comparisons.json)。',
         table(('配置','首问隐藏−免费','HVS Δ 常规校准','HVS Δ 无模型身体','HVS Δ 无身体 LM','HVS Δ 词袋'),cmp)]
    out.append(('按核心比较族的双侧精确符号检验及 Holm 校正（p≤0.05），显著正向的 HVS 比较：'+ '、'.join(wins)+'。')
               if wins else '上述 HVS 对照中，没有一项在核心比较族的双侧符号检验及 Holm 校正后显著优于对照（p≤0.05）。')
    out+=[table(('配置','隐藏实问/首机会','免费实问/首机会','隐藏实际付费动作','隐藏总扣费','假线索首问','假线索 HVS'),pay),
          '实问是抽样动作，首机会计数跨块相加；付费动作还包括后续节点，每次扣 0.030 能量。假线索是后果无关的对照，与手术对照不同。']
    return out

if __name__=='__main__':
    generate()
