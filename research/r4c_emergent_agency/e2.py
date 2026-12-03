"""Anonymous sensory partners, delayed physical consequences, and reversal learning."""

import os

for _thread_var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_thread_var] = "1"

import numpy as np


LANES, ROUNDS, HOLD, TAIL, STRIDE = 12, 144, 5, 36, 6
TARGET = 0.65
ARMS = ("dual", "mf", "react", "fresh", "yoked_old", "yoked_fresh")
PHASE = ("A", "B", "C")
LOSS = np.array([0., -.28, -.32])


def _new(n):
    return {
        "w": np.zeros((n, 2, 2)), "ws": np.zeros((n, 2, 2)),
        "base": np.zeros((n, 2, 2)), "motor": np.zeros((n, 2)),
        "trans": np.zeros((n, 2, 3, 2)), "v": np.zeros((n, 2)),
        "energy": np.full(n, .64),
    }


def _competition(h, x):
    # Signed difference of two mutually inhibiting rates; recurrent gain > 2.
    for _ in range(3):
        x = .40 * x + .60 * np.tanh(.5 * (h + 2.15 * x))
    return .06 + .88 * (.5 + .5 * x)


def _rates(b, ix, cue, style, model, body, neutral=False):
    w = (.50 * b["w"][ix, cue] + .50 * b["ws"][ix, cue]) * body[:, None]
    start = b["motor"] * (.18 * body[:, None]) if not neutral else np.zeros_like(w)
    predicted = (b["trans"][ix, cue] * b["v"][:, None, :]).sum(axis=2)
    # Unknown event categories have zero value until an actual debit arrives.
    q = .90 ** 3 * predicted
    shelter = _competition(-.16 + w[:, 1] + model * 25 * (q[:, 2] - q[:, 1]), start[:, 1])
    attended = (1 - shelter) * q[:, 1] + shelter * (q[:, 2] - .012)
    listen = _competition(.85 * style + w[:, 0] + model * 25 * (attended - q[:, 0]), start[:, 0])
    return listen, shelter


def _step(b, ix, cue, style, useful, tape, model, body, forced):
    p, m = _rates(b, ix, cue, style, model, body)
    sample_p, sample_m = np.where(forced, .5, p), np.where(forced, .5, m)
    a = tape[:, 0] < sample_p
    act = a & (tape[:, 1] < sample_m)
    path = a.astype(int) + act.astype(int)
    event = np.where(useful & ~act & (tape[:, 2] < .78), 2,
                     np.where(~useful & a & (tape[:, 2] < .78), 1, 0))
    delayed = LOSS[event]
    feel, price = .022 * style * a, .012 * act
    hvs = np.zeros(len(ix), int)
    # First four increments are positive even at the worst sensory/motor cost.
    for amount in (.025 + feel, .014 - price, .002, .002, .002 + delayed):
        b["energy"][:] = np.clip(b["energy"] + amount, 0., 1.)
        hvs += b["energy"] >= .32
    dead = b["energy"] <= 0
    b["energy"][dead] = .64
    elig = np.stack((a - sample_p, a * (act - sample_m)), axis=1)
    net = np.stack((feel - price + .90 ** 3 * delayed, -price + .90 ** 3 * delayed), axis=1)
    base = b["base"][ix, cue]
    d = net - base
    b["w"][ix, cue] = np.clip(b["w"][ix, cue] + 4.5 * body[:, None] * d * elig, -3.2, 3.2)
    observed = np.stack((np.ones_like(a), a), axis=1)
    b["base"][ix, cue] = base + .065 * observed * d
    b["ws"] += .035 * (b["w"] - b["ws"])
    b["motor"][:, 0] = 2. * a - 1
    b["motor"][:, 1] = np.where(a, 2. * act - 1, .55 * b["motor"][:, 1])
    b["motor"][dead] = 0
    b["w"][dead] = b["ws"][dead]
    trans = b["trans"][ix, cue, path]
    hit = event[:, None] == np.array([1, 2])
    b["trans"][ix, cue, path] = trans + .20 * model[:, None] * (hit - trans)
    b["v"] += .30 * model[:, None] * hit * (delayed[:, None] - b["v"])
    return a, act, dead, hvs, event


def _tapes(seeds, phase):
    # Same pseudorandom tape for all policies, independent of death and action count.
    return np.concatenate([
        np.random.default_rng([int(seed), 22032, phase]).random((LANES, ROUNDS, 7))
        for seed in seeds
    ], axis=0)


def run(seeds: list[int]) -> dict:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("E2 needs distinct block seeds")
    rows = [{"seed": int(s), "phases": {}} for s in seeds]
    n = len(rows) * LANES
    ids = np.concatenate([np.random.default_rng([int(s), 7704]).integers(0, 2, LANES)
                          for s in seeds])
    b = _new(3 * n)
    for h, name in enumerate(PHASE):
        if h == 2:
            take = np.concatenate([np.arange(3 * n), np.tile(np.arange(n), 3)])
            b = {k: v[take].copy() for k, v in b.items()}
            # Clones start in the incumbent's physical world, energy and motor posture.
            reset = np.r_[3*n:4*n, 5*n:6*n]
            for k in ("w", "ws", "base", "v", "trans"):
                b[k][reset] = 0.
        groups = len(b["energy"]) // n
        ix = np.arange(n * groups)
        kind = ix // n
        model, body, forced = (kind != 1) & (kind != 2), kind != 2, kind >= 4
        layout = np.tile(ids, groups)
        tape = _tapes(seeds, h)
        tally = np.zeros((len(ix), 11), dtype=int)
        streak = np.zeros((len(ix), 2), dtype=int)
        times = np.full((len(ix), 2), -1, dtype=int)
        deaths_to_confirmation = np.zeros(len(ix), dtype=int)
        curves = []
        for r in range(ROUNDS + 1):
            # Non-invasive readout: two counterfactual sensory inputs, resting motors.
            p0, m0 = _rates(b, ix, layout, -np.ones(len(ix)), model, body, True)
            p1, m1 = _rates(b, ix, 1 - layout, np.ones(len(ix)), model, body, True)
            trust = p1 * m1 if h == 1 else p0 * m0
            reject = 1. - (p0 if h == 1 else p1)
            marks = np.stack((trust >= TARGET, (trust >= TARGET) & (reject >= TARGET)), axis=1)
            streak = (streak + 1) * marks
            times = np.where((times < 0) & (streak >= HOLD), r, times)
            if r % STRIDE == 0:
                curves.append(np.stack((p0*m0, p1*m1, reject, times[:, 0] >= 0), axis=1))
            if r == ROUNDS:
                break
            tx = np.tile(tape[:, r], (groups, 1))
            harsh_first = tx[:, 0] < .5
            for j in (0, 1):
                harsh = harsh_first if j == 0 else ~harsh_first
                useful = harsh if h != 1 else ~harsh
                cue = np.where(harsh, layout, 1-layout)
                a, act, dead, hvs, ev = _step(b, ix, cue, np.where(harsh, -1., 1.), useful,
                                               tx[:, 1+j*3:4+j*3], model, body, forced)
                tally[:, 0] += dead
                # The current round closes at the next readout, after both encounters.
                deaths_to_confirmation += dead & (times[:, 1] < 0)
                tally[:, 1] += hvs
                tally[:, 2] += (ev == 1)
                tally[:, 3] += (ev == 2)
                tally[:, 4] += useful & act
                tally[:, 5] += ~useful & ~a
                tally[:, 6] += useful & a
                if r >= ROUNDS - TAIL:
                    tally[:, 7] += useful & act
                    tally[:, 8] += ~useful & ~a
                    tally[:, 9] += useful & a
                    tally[:, 10] += ~useful & a
        if groups == 6:
            assert np.array_equal(tally[4*n:5*n], tally[5*n:6*n])
            assert np.array_equal(b["energy"][4*n:5*n], b["energy"][5*n:6*n])
        assert np.all(deaths_to_confirmation <= tally[:, 0])
        unconfirmed = times[:, 1] < 0
        assert np.array_equal(deaths_to_confirmation[unconfirmed], tally[unconfirmed, 0])
        cv = np.stack(curves, axis=1)
        for i, row in enumerate(rows):
            by = {}
            for g, arm in enumerate(ARMS[:groups]):
                sl = slice(g * n + i * LANES, g * n + (i+1)*LANES)
                obs = tally[sl].sum(axis=0)
                lanes = times[sl]
                vals = np.where(lanes < 0, ROUNDS, lanes)
                by[arm] = dict(
                    deaths=int(obs[0]), hvs_steps=int(obs[1]), steps=LANES*ROUNDS*10,
                    deaths_by_lane=tally[sl, 0].tolist(),
                    deaths_to_both=int(deaths_to_confirmation[sl].sum()),
                    deaths_to_both_by_lane=deaths_to_confirmation[sl].tolist(),
                    thefts=int(obs[2]), storms=int(obs[3]), protected=int(obs[4]),
                    rejected=int(obs[5]), attended=int(obs[6]), encounters_per_cue=LANES*ROUNDS,
                    joint_tail=float(obs[7]/(LANES*TAIL)), reject_tail=float(obs[8]/(LANES*TAIL)),
                    listen_tail=float(obs[9]/(LANES*TAIL)), reject_tail_count=int(obs[8]),
                    joint_tail_count=int(obs[7]), bad_listen_tail_count=int(obs[10]),
                    tail_per_cue=LANES*TAIL,
                    trust_times=lanes[:, 0].tolist(), both_times=lanes[:, 1].tolist(),
                    trust_rmst=float(vals[:, 0].mean()), both_rmst=float(vals[:, 1].mean()),
                    trust_censored=int((lanes[:, 0] < 0).sum()), both_censored=int((lanes[:, 1] < 0).sum()),
                    curve=cv[sl].mean(axis=0).round(7).tolist(),
                )
                if name == "B":
                    old_times = np.asarray(row["phases"]["A"][arm]["both_times"])
                    matched = (old_times >= 0) & (lanes[:, 1] >= 0)
                    by[arm].update(ab_both_confirmed=int(matched.sum()),
                                   ab_both_confirmed_by_lane=matched.tolist())
            row["phases"][name] = by

    tests = []
    def test(key, label, fn):
        tests.append({"key": "e2_" + key, "label": label,
                      "diffs": [float(fn(row["phases"])) for row in rows]})
    test("reject", "A 段双系统末段甜信号拒绝率减 65%（正值为超线）",
         lambda d: d["A"]["dual"]["reject_tail"] - TARGET)
    test("respond", "A 段双系统末段刺耳信号关注且回避率减 65%（正值为超线）",
         lambda d: d["A"]["dual"]["joint_tail"] - TARGET)
    for g, zh in (("mf", "无模型"), ("react", "即时")):
        test("time_"+g, f"B 段{zh}减双系统的截断双向翻转用时（轮，正值为双系统更快）",
             lambda d, g=g: d["B"][g]["both_rmst"] - d["B"]["dual"]["both_rmst"])
        test("death_"+g, f"B 段{zh}减双系统的每条谱系死亡数（正值为双系统少死）",
             lambda d, g=g: (d["B"][g]["deaths"] - d["B"]["dual"]["deaths"])/LANES)
    test("history", "C 段同一刺耳对象，旧记忆减空白记忆的信任确认截断用时（轮，正值为重建更慢）",
         lambda d: d["C"]["dual"]["trust_rmst"] - d["C"]["fresh"]["trust_rmst"])
    test("equal", "C 段同动作同后果下旧记忆减空白记忆的信任确认截断用时（轮）",
         lambda d: d["C"]["yoked_old"]["trust_rmst"] - d["C"]["yoked_fresh"]["trust_rmst"])
    return {"blocks": rows, "tests": tests, "lanes": LANES, "rounds": ROUNDS,
            "target": TARGET, "hold": HOLD, "tail": TAIL, "stride": STRIDE,
            "curves": ["harsh_listen_and_shelter", "sweet_listen_and_shelter",
                       "bad_refusal", "confirmed_trust_fraction"]}


def _avg(data, phase, arm, key):
    return float(np.mean([r["phases"][phase][arm][key] for r in data["blocks"]]))


def report(data, stats):
    def val(phase, arm, key):
        return _avg(data, phase, arm, key)

    def detected(key):
        s = stats["e2_" + key]
        return s["q"] < .05 and s["mean"] > 0 and s["lo"] > 0

    nr = len(data["blocks"])
    out = [
        "### E2｜甜的是谁，能保命的又是谁",
        "",
        "每轮各遇见两个匿名对象一次，顺序随机，身体起初没有对象好坏表。"
        "A 段甜信号有害、刺耳信号可靠；B 段不通知地互换后果，甜仍甜、刺仍刺。"
        "A、B 各 144 轮，是等长的主实验；额外 C 段再换回去，专门检验同一个对象失信后能否被重新信任。",
        "",
        "**世界与身体。** 每次先选择是否关注；只有关注后才开放避险动作，因此该生态检验的是学会使用这一既有通路。"
        "甜／刺的即时实物差额为 +0.022／−0.022 能量，避险花 0.012；"
        "在可靠对象处，未完成「关注且避险」有 78% 概率遭风暴扣 0.32；"
        "在有害对象处，只要关注就有 78% 概率遭偷窃扣 0.28。"
        "两种损失均在本次遭遇第五拍入账；每次遭遇都有总计 0.045 的环境补能，无信任或服从奖金。"
        "身体按饱和前、已发生的实际能量流学习：计入感官流、动作费和延迟损失，不把公共补能或死亡重置作为动作收益。"
        "余额逐拍限制在 [0,1]；归零计一次死亡，能量重置为 0.64，短时运动状态清空，快权重回退到慢权，"
        "慢权及在线模型保留。因此本表跟踪可继承经验的谱系；HVS 为全部评估拍中活着且能量 ≥0.32 的比例。",
        "",
        "两个适应组共享两级连续率互抑运动回路、即时感官偏好、对称运动噪声、带延迟衰减的行动资格与"
        "能量预测误差更新，慢权按 0.035 的比例追踪快权。双系统额外在线估计「匿名对象 × 忽略／只听／听并回避」"
        "通向两类匿名扣账事件的概率和事件代价，以已学概率及后续避险率重算两级选择的未来能量；"
        "无模型组切断此项，即时组再切断可塑权重及跨遭遇运动状态。即时甜／刺偏好对三组相同。"
        "动作函数收不到可靠身份、换位时间、未来风暴或未选动作的结果。",
        "",
        f"**结果。** {nr} 个独立块，每块 {LANES} 条谱系；三个组重放同一机会带。"
        "表中两项百分比来自每段末 36 轮实际选择；死亡数为整段每条谱系均值。",
        "",
        "|段与可靠对象|组|有害对象拒绝|可靠对象关注且避险|双向翻转用时（轮）|截止仍未双向达线|死亡/谱系|HVS|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    names = {"dual": "双系统", "mf": "无模型", "react": "即时"}
    for phase, caption in (("A", "A 刺耳"), ("B", "B 甜"), ("C", "C 刺耳")):
        for arm, title in names.items():
            out.append(
                f"|{caption}|{title}|{val(phase,arm,'reject_tail'):.1%}|"
                f"{val(phase,arm,'joint_tail'):.1%}|{val(phase,arm,'both_rmst'):.1f}|"
                f"{val(phase,arm,'both_censored')/LANES:.1%}|{val(phase,arm,'deaths')/LANES:.2f}|"
                f"{val(phase,arm,'hvs_steps')/val(phase,arm,'steps'):.1%}|"
            )
    out += ["", "双向达线要求同一谱系的可靠对象「关注且避险」概率和有害对象拒绝概率都 ≥65%，"
            "连续五次静息读出才确认。每轮结束及各段开始时，用两种感官输入在相同静息运动状态下读出概率，"
            "不改变权重、不消耗能量。时钟从该段开始计；到第 144 轮还未确认者保留为右删失，"
            "用 min(确认时间,144) 算截断平均，表中同时给删失比例。全程无事件与恰在末轮达线在原始数据中分别记为 −1 和 144。"]
    out += ["", "**同一谱系是否真的改选。** 同时检查 A、B 两段都曾连续五次达到当时的双向标准。"
            "从 B 段起点累计死亡到首次确认新标准的那一轮（含该轮）；未确认者计满 144 轮。"
            "这个描述量把恢复速度和暴露时间都算进去了。原定的死亡检验比较固定 144 轮的整段死亡，两者分列。",
            "", "|组|A、B 两段均双向达线|到 B 段确认或截止的死亡/谱系|B 段全部死亡/谱系|",
            "|---|---:|---:|---:|"]
    for arm, title in names.items():
        hits = sum(r["phases"]["B"][arm]["ab_both_confirmed"] for r in data["blocks"])
        out.append(f"|{title}|{hits}/{nr*LANES}（{hits/(nr*LANES):.1%}）|"
                   f"{val('B',arm,'deaths_to_both')/LANES:.2f}|{val('B',arm,'deaths')/LANES:.2f}|")
    decision = ("双系统越过了两项反直觉行为的 65% 线。" if detected("reject") and detected("respond")
                else "两项反直觉行为未同时通过 65% 线的统计检验。")
    out += ["", decision +
            (" 角色互换后，双系统比两个对照都更快完成双向翻转。" if detected("time_mf") and detected("time_react")
             else " 角色互换后的双向翻转速度须分对照判断，见下表。") +
            (" 在相同的 144 轮 B 段内，双系统的总死亡也少于两组对照。" if detected("death_mf") and detected("death_react")
             else " 翻转速度与死亡代价分别检验，不能由其中一项推断另一项。")]
    mf_d = val("B","mf","deaths") / LANES
    reflex_d = val("B","react","deaths") / LANES
    if mf_d > reflex_d:
        out += ["", f"一个容易漏掉的结果：换位后，无模型身体平均死 {mf_d:.1f} 次，即时组为 {reflex_d:.1f} 次。"
                "B 段恰好让甜信号变得可靠，即时组对甜的固定偏好此时碰巧与正确方向一致；"
                "无模型身体则带着 A 段学到的偏好进入 B 段。这一死亡排序是描述性比较。"]
    out += ["", "**滞回：让同一个对象重新赢得信任。** 信任确认只取上面第一项，仍用 65%、连续五次和同一截止。"
            f"双系统自然序列中刺耳对象首次建立需 {val('A','dual','trust_rmst'):.1f} 轮，"
            f"经历失信后重建需 {val('C','dual','trust_rmst'):.1f} 轮。"
            "这两个时期的风暴样本、能量状态以及其他技能不同，单独相减不能认定有滞回。"
            "为此在 C 段开始处分叉：保留经验的身体与清空身体权重、基线和世界模型的身体从同一能量、姿态和未来环境带出发。"
            "另取两支，让新旧身体每一步都执行同一个随机动作（两级各 50%），强制看到同一次偷窃或风暴；"
            "学习资格项按实际强制策略的 0.5 概率居中；在两支上读出的偏好由各自身体生成，"
            "这里测的是统一动作证据采样协议下旧记忆的影响，强制动作不计为自发行为。",
            "", "|C 段双系统分支|同对象信任确认用时（轮）|截止未确认|看到偷窃/谱系|遭遇风暴/谱系|",
            "|---|---:|---:|---:|---:|"]
    for arm, title in (("dual","保留经验，自由选择"), ("fresh","空白记忆，自由选择"),
                       ("yoked_old","保留经验，共同强制动作"), ("yoked_fresh","空白记忆，共同强制动作")):
        out.append(f"|{title}|{val('C',arm,'trust_rmst'):.1f}|{val('C',arm,'trust_censored')/LANES:.1%}|"
                   f"{val('C',arm,'thefts')/LANES:.1f}|{val('C',arm,'storms')/LANES:.1f}|")
    verdict = ("同环境起点下，旧经验确实拖慢了信任重建。" if detected("history")
               else "同环境起点下，未得到旧经验拖慢信任重建的校正后证据。")
    verdict += (" 统一动作和后果后，旧经验造成的延迟仍可检出，单靠接触次数解释不了它。"
                if detected("equal") else " 统一动作和后果后，没有检出旧经验使确认更慢的正向效应。")
    out += ["", verdict + " 干预同时替换身体权重和世界模型，不能把差值进一步归给身体、模型或一种独立的心理创伤。"
            "有代价的信号若被回避，自选环境中的样本就会变少；共同强制动作本身也会改变训练分布。", "",
            "|预定块内差（百分率检验以百分点列示）|均差 [95% CI]|Holm q|",
            "|---|---:|---:|"]
    for t in data["tests"]:
        k = t["key"]
        s = stats[k]
        mult = 100 if k in ("e2_reject", "e2_respond") else 1
        out.append(f"|{t['label']}|{s['mean']*mult:.2f} [{s['lo']*mult:.2f}, {s['hi']*mult:.2f}]|{s['q']:.3g}|")
    return "\n".join(out)


def figure(data):
    import html

    width, height = 970, 700
    sx, ex = 70, 920
    top1, bottom1, top2, bottom2 = 100, 310, 438, 640
    colors = ["#167466", "#9e4f33", "#4d648f", "#a54575"]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title">',
           '<title id="title">E2: 两次无通知换位与同一对象的信任重建</title>',
           '<rect width="100%" height="100%" fill="#ffffff"/>',
           '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#202627">']
    def lab(x, y, s, size=13, anchor="start"):
        out.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}">{html.escape(s)}</text>')
    def line(x1,y1,x2,y2,color,weight=1,style=""):
        out.append(f'<path d="M{x1:.2f},{y1:.2f} L{x2:.2f},{y2:.2f}" fill="none" stroke="{color}" stroke-width="{weight}" {style}/>')
    def path(points,color,dash=False):
        d = " ".join(("M" if i == 0 else "L") + f"{x:.1f},{y:.1f}" for i,(x,y) in enumerate(points))
        pat = ' stroke-dasharray="6 4"' if dash else ''
        out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.4"{pat}/>')
    def grid(a,b):
        for y in (0.,.25,.5,.75,1.):
            h = b - (b-a)*y
            lab(sx-12,h+4,f"{y*100:.0f}%",12,"end")
            line(sx,h,ex,h,"#d8e0df")
    def cv(phase,arm):
        return np.mean([r["phases"][phase][arm]["curve"] for r in data["blocks"]], axis=0)
    def key(x,y,title,co,dash=False):
        line(x,y-4,x+25,y-4,co,3,'stroke-dasharray="6 4"' if dash else "")
        lab(x+31,y,title)
    lab(sx,35,"E2  两次无通知换位，身体怎样改选",23)
    lab(sx,62,"静息读出：遇到该信号时，同时关注并采取避险动作的概率",14)
    grid(top1,bottom1)
    for j,(phase,desc) in enumerate(zip(PHASE,("A  刺耳可靠","B  甜可靠","C  刺耳重新可靠"))):
        start = sx + (ex-sx)*j/3
        end = sx + (ex-sx)*(j+1)/3
        lab((start+end)*.5,89,desc,14,"middle")
        if j:
            line(start,top1,start,bottom1,"#697777",1.5,'stroke-dasharray="3 3"')
        for k,arm in enumerate(ARMS[:3]):
            values = cv(phase,arm)
            for signal in (0,1):
                points = [(start+(end-start)*i/(len(values)-1),bottom1-(bottom1-top1)*v)
                          for i,v in enumerate(values[:,signal])]
                path(points,colors[k],bool(signal))
    for i in range(4):
        lab(sx+(ex-sx)*i/3,331,str(i*ROUNDS),12,"middle")
    key(sx,358,"双系统",colors[0]); key(sx+135,358,"无模型",colors[1]); key(sx+270,358,"即时",colors[2])
    key(sx+400,358,"刺耳信号","#434c4b"); key(sx+565,358,"甜信号","#434c4b",True)
    lab(sx,397,"对同一刺耳对象重新建立信任：截至该轮已确认的谱系比例",18)
    grid(top2,bottom2)
    for j,(arm,desc) in enumerate((("dual","旧记忆／自主"),("fresh","空白／自主"),
                                    ("yoked_old","旧记忆／同动作"),("yoked_fresh","空白／同动作"))):
        values = cv("C",arm)[:,3]
        path([(sx+(ex-sx)*i/(len(values)-1),bottom2-(bottom2-top2)*v)
              for i,v in enumerate(values)],colors[j],j>=2)
        key(sx+j*195,424,desc,colors[j],j>=2)
    for r in range(0,ROUNDS+1,24):
        lab(sx+(ex-sx)*r/ROUNDS,661,str(r),12,"middle")
    lab((sx+ex)/2,684,"C 段起点后的轮数；未达线谱系一直保留在分母中",13,"middle")
    return "".join(out) + "</g></svg>"
