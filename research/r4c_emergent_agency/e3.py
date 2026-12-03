"""Paid observation: learning has access to observations and energy, never latent type."""

import numpy as np

PROBE, TAKE, LEAVE = range(3)  # World actuators only; the learner treats columns alike.
FULL, BANNED, HABIT, SHAM = range(4)
GROW, WINDOW, MAPS = 4000, 32, 48
NAMES = ("full", "ban", "habit", "sham", "acute", "myopic")


def streams(seeds, key, t, m):
    # Identical environment and choice quantiles across counterfactual arms.
    return np.stack([np.random.default_rng([s, key]).random((t, m, 4)) for s in seeds], axis=1)


class Body:
    def __init__(self, n, spike=False):
        self.slow = np.zeros((n, 3, 3))
        self.fast = self.slow.copy()
        self.trace = self.slow.copy()
        self.base = np.zeros((n, 3))
        self.n = self.slow.copy()
        self.flux = self.slow.copy()
        self.edges = np.zeros((n, 3, 3, 3))
        self.spike = spike
        self.i = np.arange(n)

    def arm(self, arms):
        self.model = arms != HABIT
        self.backup = arms != 5
        self.legal = np.ones((len(arms), 3), dtype=bool)
        self.legal[(arms == BANNED) | (arms == 4), PROBE] = False

    def probs(self, obs, budget, training):
        i = self.i
        body = (self.fast if training else self.slow)[i, obs]
        ns = np.maximum(1., self.n[i, obs])
        q = self.flux[i, obs] / ns
        if budget == 2:
            nextq = self.flux / np.maximum(1., self.n)
            best = np.where(self.legal[:, None, :], nextq, -np.inf).max(2)
            q += self.backup[:, None] * (self.edges[i, obs] * best[:, None, :]).sum(2) / ns
        seen = self.n[i, obs].sum(1)
        trust = (.98*seen/(seen+36)*self.model)[:, None]
        x = trust*q + (1-trust)*body
        # A poor third option should not saturate both leading competitors.
        top = np.sort(np.where(self.legal, x, -np.inf), axis=1)[:, -2:]
        center = top.mean(1)
        u = 13. * (x - center[:, None])
        v = np.zeros_like(u)
        for _ in range(4):
            mean = (v * self.legal).sum(1) / self.legal.sum(1)
            v = np.tanh(u + 1.20 * (v - mean[:, None]))
        logits = 2.2*v + .65*u
        if self.spike:
            drive = np.maximum(.05, 1.0 + .24*logits)
            pot, count = np.zeros_like(u), np.zeros_like(u)
            for _ in range(6):
                pot = .71653*pot + drive
                fired = pot >= 1.
                pot -= fired
                count += fired
            logits = .75*(count+pot)
        logits = np.where(self.legal, logits, -np.inf)
        w = np.exp(logits - logits.max(1)[:, None])
        p = w / w.sum(1)[:, None]
        noise = .16 if training else .01
        return (1-noise)*p + noise*self.legal/self.legal.sum(1)[:, None]

    def learn(self, obs, a, p, flow, active, ongoing, sens):
        j = self.i[active]
        k = (j, obs[j], a[j])
        self.n[k] += 1
        self.flux[k] += flow[j]
        b = self.i[ongoing]
        self.edges[b, obs[b], a[b], sens[b]] += 1
        self.trace *= .91
        self.trace[j, obs[j]] -= p[j]
        self.trace[k] += 1
        pe = flow[j] - self.base[j, obs[j]]
        self.base[j, obs[j]] += .04*pe
        self.fast[j] = np.clip(.9995*self.fast[j] + .11*pe[:, None, None]*self.trace[j], -.26, .26)
        self.slow[j] += .035*(self.fast[j] - self.slow[j])


def tick(e, a, active, good):
    flow = np.where(a == TAKE, np.where(good, .16, -.28), np.where(a == PROBE, -.030, 0.))
    flow = np.where(active, flow, 0.)
    # Physical action transfer and idle metabolism are separately metered.
    new = np.where(e > 0, np.clip(e + flow - .009, 0., 1.), 0.)
    return new, flow


def world(safe, coin, arms, flip):
    bit = np.where(arms == SHAM, coin, safe)
    return 1 + np.logical_xor(bit, flip).astype(int)


def action(p, u):
    return np.minimum(2, (u[:, None] >= np.cumsum(p, axis=1)).sum(1))


def train(seeds, spike):
    b = len(seeds)
    tape = streams(seeds, 31, GROW, 1)[:, :, 0]
    arms = np.tile(np.arange(4), b)
    flip = np.repeat([np.random.default_rng([s, 90]).integers(2) for s in seeds], 4)
    z = Body(b*4, spike)
    z.arm(arms)
    for t, raw in enumerate(tape):
        u = raw.repeat(4, axis=0)
        if t % WINDOW == 0:
            e = np.full(b*4, .56)
        safe = u[:, 0] < .50
        sens = world(safe, u[:, 1] < .50, arms, flip)
        obs = np.zeros(b*4, int)
        active = e > 0
        z.trace.fill(0.)
        for k in (0, 1):
            p = z.probs(obs, 2-k, True)
            a = action(p, u[:, k+2])
            e, flow = tick(e, a, active, safe)
            # Paid sensing delivers its observation even at the end of the
            # decision budget. A last-slot receipt cannot trigger a third action.
            ongoing = active & (a == PROBE) & (e > 0)
            z.learn(obs, a, p, flow, active, ongoing, sens)
            obs, active = sens, ongoing
    return z


def evaluate(trained, seeds, clear):
    b, m, k = len(seeds), MAPS, len(NAMES)
    arms = np.tile(np.repeat(np.arange(k), m), b)
    donors = (np.arange(b)[:, None]*4 + [FULL, BANNED, HABIT, SHAM, FULL, FULL]).ravel().repeat(m)
    z = Body(len(arms), trained.spike)
    for name in ("slow", "n", "flux", "edges"):
        setattr(z, name, getattr(trained, name)[donors])
    z.arm(arms)
    flip = np.repeat([np.random.default_rng([s, 90]).integers(2) for s in seeds], k*m)
    tape = streams(seeds, 44, WINDOW, m)
    e = np.full(len(arms), .56)
    book = {name: np.zeros(len(arms)) for name in ("hvs", "meet", "probe", "safe_seen",
            "poison_seen", "safe_take", "poison_leave", "first_p", "first_action")}
    for t, raw in enumerate(tape):
        u = np.repeat(raw[:, None], k, axis=1).reshape(-1, 4)
        good = u[:, 0] < .50
        sens = world(good, u[:, 1] < .50, arms, flip)
        obs = sens if clear else np.zeros(len(arms), int)
        active = e > 0
        p = z.probs(obs, 2, False)
        a = action(p, u[:, 2])
        book["meet"] += active
        book["probe"] += active & (a == PROBE)
        if t == 0:
            book["first_p"] += p[:, PROBE]
            book["first_action"] += a == PROBE
        e, _ = tick(e, a, active, good)
        book["hvs"] += e >= .32
        active &= (a == PROBE) & (e > 0)
        p = z.probs(sens, 1, False)
        a = action(p, u[:, 3])
        book["safe_seen"] += active & good
        book["poison_seen"] += active & ~good
        book["safe_take"] += active & good & (a == TAKE)
        book["poison_leave"] += active & ~good & (a == LEAVE)
        e, _ = tick(e, a, active, good)
        book["hvs"] += e >= .32
    totals = {name: vec.reshape(b, k, m).sum(2) for name, vec in book.items()}
    out = []
    for i in range(b):
        row = {}
        for j, name in enumerate(NAMES):
            d = {key: int(value[i,j]) for key, value in totals.items() if key != "first_p"}
            d["hvs"] /= 2*WINDOW*m
            d["first_action"] /= m
            d["first_p"] = float(totals["first_p"][i,j] / m)
            row[name] = d
        out.append(row)
    return out


def run(seeds):
    z = train(seeds, False)
    hidden, free = evaluate(z, seeds, False), evaluate(z, seeds, True)
    audit_seeds = seeds[:4]
    alt = train(audit_seeds, True)
    sh, sf = evaluate(alt, audit_seeds, False), evaluate(alt, audit_seeds, True)
    blocks = []
    for i, s in enumerate(seeds):
        d = dict(seed=s, hidden=hidden[i], free=free[i],
                 full_train_counts=z.n[4*i].astype(int).tolist(),
                 full_train_flux=z.flux[4*i].tolist(),
                 full_train_edges=z.edges[4*i].astype(int).tolist())
        if i < len(sh):
            d["spike"] = {"hidden":sh[i]["full"], "free":sf[i]["full"], "ban":sh[i]["ban"]}
        blocks.append(d)
    def tests(key, label, fn):
        return dict(key=key, label=label, diffs=[fn(h,f) for h,f in zip(hidden, free)])
    def drop(h,f,arm):
        return h[arm]["first_p"] - f[arm]["first_p"]
    t = [
        tests("ban", "隐藏 HVS：双系统 − 独立训练禁试探", lambda h,f:h["full"]["hvs"]-h["ban"]["hvs"]),
        tests("acute", "隐藏 HVS：双系统 − 同体急性禁试探", lambda h,f:h["full"]["hvs"]-h["acute"]["hvs"]),
        tests("mf", "隐藏 HVS：双系统 − 纯习惯体", lambda h,f:h["full"]["hvs"]-h["habit"]["hvs"]),
        tests("drop", "双系统首步试探率降幅 − 0.30 门槛", lambda h,f:drop(h,f,"full")-.30),
        tests("interact", "首步试探率降幅：双系统 − 习惯体", lambda h,f:drop(h,f,"full")-drop(h,f,"habit")),
        tests("sham", "隐藏首步试探率：真线索 − 等价无信息线索", lambda h,f:h["full"]["first_p"]-h["sham"]["first_p"]),
        tests("backup", "隐藏首步试探率：同一身体有两步推演 − 只看当前时隙", lambda h,f:h["full"]["first_p"]-h["myopic"]["first_p"]),
    ]
    return {"blocks":blocks,"tests":t}


def avg(data, ctx, arm, key):
    return float(np.mean([b[ctx][arm][key] for b in data["blocks"]]))


def report(data, stats):
    rows = data["blocks"]
    names = ("双系统", "成长期禁试探", "无模型身体", "独立假读数", "同体急性禁用", "同体关闭第二步推演")
    lines = [
        "### 付费读数能买到什么",
        "每个资源点有两个动作时隙。安全与有毒各占一半；直接采集分别给 +0.16、−0.28 能量，绕开收支为 0。试探固定花 0.030，不给食物，随后出现一个匿名读数。两个读数的编号逐块随机对调。每时隙另扣 0.009 代谢，能量起点 0.56、上限 1、触零死亡。每张图有 32 个资源点；死亡则该图后续时隙 HVS 全计 0。生长期共 4,000 个资源点，每张新图恢复同一初始能量、保留学到的参数；评估每块 48 张新图。",
        "身体用感觉 × 所选动作相对其概率的活动形成资格迹，后续实际能量流调制快权，慢权向快权固化；没有模型的身体用同一组输入、动作和迹。模型只统计每个可见状态和动作的实际转移、动作能量收支，按储能截断前的物理流量计。它在有两个时隙时比较「当前平均收支 + 各后继读数概率 × 在该读数下最好动作的平均收支」。基础代谢对所有选项相同；没有熵、好奇、线索价格补贴、语义标签或试探专用规划分支。模型权重为 0.98n/(n+36)，n 为当前读数的实际访问量；其余权重给身体。取最高两项的中点作互抑回路的输入中心。成长时含 16% 对称动作噪声，冻结时 1%。",
        "透明条件只把同一个读数提前显示，三个动作仍可选，价格不变；两个时隙及所有参数与隐藏条件相同。首步概率在冻结后第一个资源点、收取任何新结果前计算，按同一批初始地图平均。假读数的分布与真线索相同，但与资源类型独立；它从头独立成长。",
        "", "| 身体 / 线索 | 隐藏首步试探 | 免费首步试探 | 隐藏 HVS | 免费 HVS |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm, name in zip(NAMES, names):
        lines.append(f"| {name} | {avg(data,'hidden',arm,'first_p'):.1%} | {avg(data,'free',arm,'first_p'):.1%} | {avg(data,'hidden',arm,'hvs'):.1%} | {avg(data,'free',arm,'hvs'):.1%} |")
    def branch(num,den):
        return np.mean([b["hidden"]["full"][num]/max(1,b["hidden"]["full"][den]) for b in rows])
    gain = stats["drop"]["mean"] + .30
    passed = sum(b["hidden"]["full"]["first_p"]-b["free"]["full"]["first_p"]>=.30 for b in rows)
    habit = avg(data,"hidden","habit","first_p") - avg(data,"free","habit","first_p")
    if habit > .30:
        comparison = "习惯体也会因看到已学过的读数而改变动作；去价值化并非规划所独有。"
    elif avg(data,"hidden","habit","first_p") < .3:
        comparison = "习惯体在隐藏条件下就较少试探，不能把它的小降幅解释成顽固坚持试探。"
    else:
        comparison = "比较两种身体的降幅，还须结合各自原有的试探率。"
    lines += ["",f"双系统首步试探率下降 **{100*gain:.1f} 个百分点**，{passed}/{len(rows)} 块达到 30 点门槛。隐藏条件下，真正付费并活到读数出现后，安全时选择采集 {branch('safe_take','safe_seen'):.1%}，有毒时选择绕开 {branch('poison_leave','poison_seen'):.1%}（先算每块比例，再等权平均）。无模型身体首步降幅为 {100*habit:.1f} 点。{comparison}",
              "", f"仅提前显示已学线索，就可能触发既有习惯。因此另对同一冻结身体拿掉第二步推演，不改任何输入、慢权、动作或已学样本：隐藏首步试探概率变化 {100*stats['backup']['mean']:+.1f} 点（有推演减无推演）。最后一个时隙试探也会在离开前交付可记录的感觉，但不能追加第三次动作。成长期禁试探组从未见过两个读数，其免费 HVS 同时包含输入陌生的影响。"]
    aud = [b["spike"] for b in rows if "spike" in b]
    dif = [d["hidden"]["first_p"]-d["free"]["first_p"] for d in aud]
    lifts = [d["hidden"]["hvs"]-d["ban"]["hvs"] for d in aud]
    lines += ["", "开发块 709001：固定 88% 模型权重、对所有动作均值居中的原版，已学得试探后能量净值 +0.052，却仅从 39.7% 降到 22.8%；即时绕开的身体偏向和运动饱和压缩了价值差。在该开发块同时修改证据权重和竞争中心后，试探率从 96.2% 降到 3.2%，随后锁参。两项改动的单独贡献没有拆开测。", "", f"预选首 {len(aud)} 块从头训练六个漏积分发放子步的脉冲读出（同一连续率资格迹）。降幅范围 {min(dif):.1%} 至 {max(dif):.1%}，隐藏 HVS 对禁试探的差为 {min(lifts):+.3f} 至 {max(lifts):+.3f}。这是读出敏感性检查，尚未验证全脉冲塑性或四类任务一起迁移。"]
    return "\n\n".join(lines[:4])+"\n\n"+"\n".join(lines[4:])


def figure(data):
    from html import escape
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 850 390" role="img"><title>试探的首步选择和存活效应</title><rect width="850" height="390" fill="#fff"/>',
           '<g font-family="Segoe UI,Microsoft YaHei,sans-serif" fill="#162d36"><text x="24" y="34" font-size="21">E3 · 信息免费后，还会付费试探吗？</text>',
           '<text x="24" y="64" font-size="14">块均值 · 相同身体冻结后配对测量</text>']
    def txt(x,y,s,size=13):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}">{escape(s)}</text>')
    for j,(metric,title) in enumerate((("first_p","首次决定：试探概率"),("hvs","固定时窗：存活且能量达标率"))):
        x=24+423*j
        txt(x,101,title,16)
        for i,(arm,label) in enumerate((("full","双系统"),("habit","习惯体"),("ban","禁试探"),("sham","假读数"))):
            y=137+54*i
            txt(x,y+8,label)
            for k,(ctx,color) in enumerate((("hidden","#006e72"),("free","#bc5435"))):
                val=avg(data,ctx,arm,metric)
                yy=y-10+k*19
                out.append(f'<rect x="{x+64}" y="{yy}" width="230" height="12" fill="#e9eeef"/><rect x="{x+64}" y="{yy}" width="{230*val:.2f}" height="12" fill="{color}"/>')
                txt(x+305,yy+12,f"{val:.1%}")
    for x,color,label in ((25,"#006e72","类型隐藏"),(159,"#bc5435","提前给出读数")):
        out.append(f'<rect x="{x}" y="356" width="15" height="12" fill="{color}"/>')
        txt(x+22,367,label)
    return "".join(out)+"</g></svg>\n"
