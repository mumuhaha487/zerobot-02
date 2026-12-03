"""E1: a common two-route world, microscopic tie breaking and cold body transplants."""
import base64
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


N, STEPS = 16, 200
ARMS = ("full", "no_feedback", "no_allostasis", "noise", "fixed_need")
NAMES = dict(zip(ARMS, ("完整", "无慢权正反馈", "无异稳态写入", "等方差持久噪声", "需求增益恒定")))
HOURS, TAU_W, TAU_E, BASAL = 24., 240., 600., .001
PANEL_N, MICRON, MARGIN = 101, 1.e-5, .08
ITEMS = {
    "retention": "完整组跨冷启动身份保留率减去 85% 门槛",
    "shape_noise": "完整减等方差持久噪声：标准化内间隙",
    "feedback_shape": "完整减关闭慢权正反馈：冷启动后双流派共存指数",
    "allostasis_shape": "完整减关闭异稳态写入：冷启动后双流派共存指数",
    "need_shape": "完整减恒定需求增益：冷启动后双流派共存指数",
    "within_between": "不同个体跨日行为距离减同一个体跨日距离",
    "surgery": "双向慢权交换减假手术：立即跟随相反供体方向的比例",
}


def _rng(seed, port):
    return np.random.default_rng([int(seed), int(port), 4101])


def _fresh():
    return dict(w=np.zeros(N), motor=np.zeros(N), elig=np.zeros(N),
                fuel=np.full(N, .61), cnt=np.zeros((N, 2, 2)),
                val=np.zeros((N, 2, 2)))


def _row_bytes(state, i):
    return b"".join(np.ascontiguousarray(a[i], dtype="<f8").tobytes()
                    for a in state.values())


def _backup(cnt, val):
    # Observed action -> food / damage terminals -> conditional energy delivery.
    p = (cnt + .5) / (cnt.sum(axis=-1, keepdims=True) + 1.)
    v = (val + 1.) / (cnt + 1.)
    q = (p * v).sum(axis=-1)
    return q[..., 1] - q[..., 0]


def _motor(previous, w, prediction, context, ticks=6):
    x = previous
    drive = 2. * w + .15 * prediction + context
    for _ in range(ticks):
        x = .50 * x + .50 * np.tanh(1.30 * x + drive)
    return x


def _tape(seed):
    r = _rng(seed, 1)
    weather = r.uniform(-1., 1., STEPS)
    rich = r.random(STEPS) < .73
    start = r.uniform(-MICRON, MICRON, (4, N))
    # At opening both routes cost the same. Later fees are common to all bodies.
    fee = r.uniform(-.16, .16, STEPS)
    fee[0] = 0.
    return weather, rich, start, fee


def _grow(world, arm):
    weather, rich, kick, fee = world
    s = _fresh()
    initial = [hashlib.sha256(_row_bytes(s, i)).hexdigest() for i in range(N)]
    assert len(set(initial)) == 1
    w, m, e, fuel, cnt, val = s.values()
    low = fuel.copy()
    viable, efforts = np.zeros(N, int), np.zeros(N, int)
    for t in range(STEPS):
        alive = fuel > 0
        x = _motor(m, w, _backup(cnt, val), fee[t] + (kick[t] if t < 4 else 0.),
                   ticks=120 if t == 0 else 6)
        route = (x > 0).astype(int)
        if t == 0:
            first_risk = route.copy()
        # One route per harvest; both have the same expected gross yield (1.19).
        gross = np.where(route, 2. if rich[t] else -1., 1.19 + .12 * weather[t])
        net = .019 * (gross - .88 + (route - .5) * fee[t])
        after = np.clip(fuel + net, 0., 1.)
        after = np.where(alive, after, 0.)
        realized = (after - fuel) / .019
        deficit = .8 if arm == "fixed_need" else .32 + 1.3 * (1. - fuel)
        # Bounded reserve limits usable credit: no reward for overflowing storage.
        signed_rate = 2. * route - 1.
        e[:] = np.where(alive, .5 * e + .5 * signed_rate, 0.)
        local = (0. if arm == "no_allostasis" else
                 .55 * deficit * e * np.clip(realized, -1.8, 1.8))
        recurrent = 0. if arm == "no_feedback" else .92 * np.tanh(2.25 * w)
        w[:] = np.where(alive, np.clip(w + .095 * (local + recurrent - w), -1.2, 1.2), w)
        terminal = (gross > 0).astype(int)
        rows = np.flatnonzero(alive)
        cnt[rows, route[rows], terminal[rows]] += 1.
        val[rows, route[rows], terminal[rows]] += realized[rows]
        m[:] = np.where(alive, x, 0.)
        fuel[:] = after
        low = np.minimum(low, fuel)
        viable += alive & (fuel >= .32)
        efforts += alive & (route == 1)
    return dict(w=w, motor=m, prediction=_backup(cnt, val), fuel=fuel,
                low=low, hvs=float(viable.sum() / (N * STEPS)),
                visits=efforts, first_risk=first_risk, initial=initial[0], n_unique_initial=len(set(initial)))


def _sleep(fuel, hours):
    # Neutral dormancy: dE/dh = -E / TAU_E - BASAL; zero is absorbing.
    return np.maximum(0., fuel * np.exp(-hours / TAU_E) +
                      BASAL * TAU_E * np.expm1(-hours / TAU_E))


def _panel(seed, day):
    r = _rng(seed, 200 + day)
    # Stratified road-cost differences, independently jittered each probe day.
    return -2.8 + 5.6 * (np.arange(PANEL_N) + r.random(PANEL_N)) / PANEL_N


def _assay(w, prediction, panel):
    return (_motor(0., w[..., None], np.asarray(prediction)[..., None], panel) > 0).mean(-1)


def _labels(score):
    return np.where(score > .5 + MARGIN, 1, np.where(score < .5 - MARGIN, -1, 0))


def _gaps(xx):
    xx = np.asarray(xx)
    g = np.diff(np.sort(xx, axis=-1), axis=-1)[..., 2:-2].max(-1)
    return g / np.maximum(np.std(xx, axis=-1), 1.e-12)


def _null():
    r = _rng(0, 341)
    return [_gaps(v) for v in (r.normal(size=(8191, N)), r.uniform(size=(8191, N)))]


def _shape(x, ref):
    gap = float(_gaps(x))
    p = [(1 + int((r >= gap).sum())) / (len(r) + 1) for r in ref]
    width = float(np.diff(np.sort(x))[2:-2].max())
    return dict(gap=gap, width=width, p_gauss=p[0], p_flat=p[1],
                separated=bool(max(p) < .05 and width >= 2 * MARGIN))


def _surgery(a, seed):
    w, m, q, fuel = (a[k] for k in ("w", "motor", "prediction", "fuel"))
    pre = _assay(w, q, _panel(seed, 0))
    label = np.where(fuel > 0, _labels(pre), 0)
    r = _rng(seed, 35)
    lo, hi = (r.permutation(np.flatnonzero(label == typ)) for typ in (-1, 1))
    n = min(len(lo), len(hi))
    recipient = np.r_[lo[:n], hi[:n]]
    donor = np.r_[hi[:n], lo[:n]]
    # Only the slow weight crosses. Recipient retains the live motor and learned map.
    def operate(source):
        return np.where(_motor(m[recipient].copy(), w[source].copy(), q[recipient], 0.) > 0, 1, -1)
    swapped, sham = operate(donor), operate(recipient)
    pair_ok = (swapped == label[donor])
    pair_sham = (sham == label[donor])
    return dict(pairs=n, recipient=recipient.tolist(), donor=donor.tolist(),
                swap_choice=swapped.tolist(), sham_choice=sham.tolist(), donor_label=label[donor].tolist(),
                swap=float(pair_ok.mean()) if n else 0., sham=float(pair_sham.mean()) if n else 0.,
                both=int((pair_ok[:n] & pair_ok[n:]).sum()))


def _pack(x):
    return base64.b64encode(np.ascontiguousarray(x, dtype="<f8").tobytes()).decode("ascii")


def _cold_process(rows):
    out = []
    for seed, packed in rows:
        # Only anonymized slow bytes and the public assay seed enter a fresh process.
        w = np.frombuffer(base64.b64decode(packed, validate=True), dtype="<f8").reshape(len(ARMS), N)
        if not np.isfinite(w).all():
            raise ValueError("invalid cold weight")
        out.append([_assay(w * np.exp(-day * HOURS / TAU_W), 0., _panel(seed, day)).tolist()
                    for day in (1, 2)])
    return out


def run(seeds):
    seeds = [int(s) for s in seeds]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("E1 requires distinct block seeds")
    pending, payload = [], []
    for seed in seeds:
        world = _tape(seed)
        arms = {k: _grow(world, k) for k in ARMS if k != "noise"}
        unchanged = _grow((world[0], world[1], np.zeros_like(world[2]), world[3]), "full")
        zero_kick_sd = float(unchanged["w"].max() - unchanged["w"].min())
        if zero_kick_sd != 0. or np.ptp(unchanged["visits"]) != 0:
            raise AssertionError("zero-kick clones diverged")
        full = arms["full"]
        z = _rng(seed, 79).normal(size=N)
        w0 = full["w"]
        noisy = w0.mean() + w0.std() * (z-z.mean()) / z.std()
        # The post-growth intervention retains the live body's fast map and health.
        arms["noise"] = dict(full, w=noisy)
        perm = _rng(seed, 87).permutation(N)
        payload.append([seed, _pack(np.stack([arms[k]["w"][perm] for k in ARMS]))])
        pending.append((seed, arms, np.argsort(perm), world, zero_kick_sd))
    env = os.environ.copy()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_MAX_THREADS"):
        env[key] = "1"
    sub = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--cold"],
                         input=json.dumps(payload), text=True, capture_output=True, env=env)
    if sub.returncode:
        raise RuntimeError("E1 cold worker: " + sub.stderr)
    cold = json.loads(sub.stdout)
    if cold["pid"] == os.getpid() or len(cold["scores"]) != len(pending):
        raise AssertionError("cold isolation failed")
    ref, blocks = _null(), []
    for (seed, arms, back, world, zero_kick_sd), raw in zip(pending, cold["scores"]):
        days = np.asarray(raw)[:, :, back]
        full = arms["full"]
        result = dict(seed=seed, clone_sha256=full["initial"], initial_unique=full["n_unique_initial"],
                      tape_sha256=hashlib.sha256(b"".join(t.tobytes() for t in world)).hexdigest(),
                      kick_max=float(np.max(np.abs(world[2]))), zero_kick_weight_range=zero_kick_sd,
                      arms={}, surgery=_surgery(full, seed))
        for j, k in enumerate(ARMS):
            a = arms[k]
            fuel1, fuel2 = (_sleep(a["fuel"], h) for h in (HOURS, 2*HOURS))
            pre = np.where(a["fuel"] > 0., _assay(a["w"], a["prediction"], _panel(seed, 0)), .5)
            post = np.where(fuel1 > 0., days[0, j], .5)
            later = np.where(fuel2 > 0., days[1, j], .5)
            labels, postlab = _labels(pre), _labels(post)
            distance = np.abs(post[:, None] - later[None, :])
            diag = float(np.diag(distance).mean())
            off = float(distance[~np.eye(N, dtype=bool)].mean())
            result["arms"][k] = dict(pre=pre.tolist(), h24=post.tolist(), h48=later.tolist(),
                weights=a["w"].tolist(), weights_sd=float(a["w"].std()), **_shape(post, ref),
                retain=float(((labels == postlab) & (labels != 0)).mean()),
                classified=float(np.mean(postlab != 0)),
                coexist=float(2 * min((postlab < 0).sum(), (postlab > 0).sum()) / N),
                negative=int((postlab < 0).sum()),
                positive=int((postlab > 0).sum()), self_distance=diag, other_distance=off,
                training_hvs=a["hvs"], min_growth_fuel=float(a["low"].min()),
                growth_dead=int((a["fuel"] <= 0.).sum()), h24_dead=int((fuel1 <= 0.).sum()),
                h48_dead=int((fuel2 <= 0.).sum()), h24_min_fuel=float(fuel1.min()),
                risk_visits=a["visits"].tolist(), first_risk=a["first_risk"].tolist(),
                first_post_agree=float(np.mean((2*a["first_risk"]-1) == postlab)))
        if not np.isclose(result["arms"]["noise"]["weights_sd"], result["arms"]["full"]["weights_sd"]):
            raise AssertionError("noise variance mismatch")
        blocks.append(result)
    def diffs(b):
        a, op = b["arms"], b["surgery"]
        f = a["full"]
        return (f["retain"]-.85, f["gap"]-a["noise"]["gap"],
                f["coexist"]-a["no_feedback"]["coexist"],
                f["coexist"]-a["no_allostasis"]["coexist"],
                f["coexist"]-a["fixed_need"]["coexist"],
                f["other_distance"]-f["self_distance"], op["swap"]-op["sham"])
    delta = list(zip(*(diffs(b) for b in blocks)))
    tests = [dict(key=k, label=v, diffs=list(ds)) for (k, v), ds in zip(ITEMS.items(), delta)]
    return dict(blocks=blocks, tests=tests)


def report(data, stats):
    blocks = data["blocks"]
    count = len(blocks)
    def series(k, metric):
        return np.asarray([b["arms"][k][metric] for b in blocks])
    def mean(k, metric):
        return float(series(k, metric).mean())
    n_modes = int(series("full", "separated").sum())
    eligible = sum(b["surgery"]["pairs"] for b in blocks)
    two = sum(b["surgery"]["both"] for b in blocks)
    supported = lambda k: stats[k]["q"] < .05 and stats[k]["mean"] > 0
    retained = mean("full", "retain")
    shares = stats["retention"]
    aligned = mean("full", "first_post_agree")
    visits_by_style = {}
    for sign, name in ((-1, "稳健派"), (1, "风险派")):
        rates = []
        for b in blocks:
            a = b["arms"]["full"]
            members = _labels(np.asarray(a["h24"])) == sign
            if members.any():
                rates.append(float(np.mean(np.asarray(a["risk_visits"])[members])))
        visits_by_style[name] = (f"{np.mean(rates):.1f}/{STEPS} 次（{np.mean(rates)/STEPS:.1%}，{len(rates)} 块）"
                                 if rates else "无可分组个体")
    result = [
        "### E1：同一世界里，最初一次微小偏向能否长成稳定流派？",
        "",
        f"**读数。** {count} 个独立世界各放入 16 个克隆。完整组有 {n_modes}/{count} 块出现两个分离的行为群；跨过 24 小时且保留原流派的克隆占 {retained:.1%}（块级均值的 95% CI {shares['lo']+.85:.1%} 至 {shares['hi']+.85:.1%}）。第一次收获选的路线与冷启动流派一致的比例为 {aligned:.1%}。",
        "",
        "每个比例先在 16 个克隆内计算，再在世界之间取平均。“共存”是较小流派人数乘二再除以 16；16 个克隆全站在同一边时，保留率可以很高，共存值仍为零。",
        "",
        "| 条件 | 分离世界数 | 稳健 / 风险 / 未定（人/块） | 共存 | 24 h 保留 | 标准化间隙 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k in ARMS:
        a, z = mean(k, "negative"), mean(k, "positive")
        result.append(f"| {NAMES[k]} | {series(k,'separated').sum()}/{count} | {a:.1f} / {z:.1f} / {N-a-z:.1f} | {mean(k,'coexist'):.1%} | {mean(k,'retain'):.1%} | {mean(k,'gap'):.2f} |")
    gap = np.max(np.abs(series("noise", "weights_sd") - series("full", "weights_sd")))
    result += [
        "",
        f"**测验偏好与实际觅食。** 成长时的自然路价差仅在 ±0.16 内变化；测验把路价差扩至 ±2.8，衡量面对多大价差才肯换路。因此，测验选择率不能直接当作平常的觅食频率。按完整组 24 h 冷启动身份回看成长记录，风险派实际选择风险路线平均 {visits_by_style['风险派']}，稳健派为 {visits_by_style['稳健派']}。先在每个有该流派的世界内对克隆取均值，再等权平均这些世界；未定者不分组。",
        "",
        f"**行为随哪份记忆走？** 在相同道路价格下，24 h 到 48 h 的风险路线选择率差，同一个体平均 {mean('full','self_distance'):.1%}，换成同块另一个个体为 {mean('full','other_distance'):.1%}。休眠前按偏好相反配成 {eligible} 对，在活体间交换慢权，{two} 对的两个受体都在下一个中性路口改选供体路线。各块受体向供体翻转率：移植 {np.mean([b['surgery']['swap'] for b in blocks]):.1%}，原样回装的假手术 {np.mean([b['surgery']['sham'] for b in blocks]):.1%}。无可配对个体的块在移植差中记零；受体保留自己的运动态与已学转移模型。",
        "",
        "**怎样长大。** 每个身体从相同的慢权、运动率、资格迹、能量及零经验表开始（每块逐个 SHA-256 比对）；不输入克隆编号。200 次收获中，每次只能走一条路：稳健路收益为 1.19 加共同天气扰动 ±0.12；风险路以 73% 概率得 2，否则损失 1。两路期望毛收益均为 1.19，短期风险不同。每步支付 0.88 代谢和有符号路价，再以 0.019 的比例结算进 [0,1] 的能量账本，耗尽则永久死亡。所有克隆共享天气、灾害和路价；仅前 4 次感觉输入有各自不超过 0.00001 的微扰，之后不再使用私有随机数。",
        "",
        "两组运动率相互竞争，用有符号差值 x 表示：x 向 tanh(1.30x + 2w + 0.15ΔQ + 路况) 松弛，每次向目标走一半。ΔQ 根据亲历的“路线→食物/损伤”概率及各类事件的条件净能量重新估值，两个路线使用同一初始估计。身体和模型都读取已结算的余额差，包含代谢、路价与储能上下限；满仓溢出的食物不算收益。成长期 w 按漏泄、0.92·tanh(2.25w) 的反馈，以及饥饿程度 × 路线资格迹 × 净能量更新。两个流派的标签只在测量时使用。关正反馈删除上述 tanh(w) 项；关异稳态写入仅保留漏泄和反馈；恒定需求对照把饥饿增益换成 0.8，保留奖惩学习。",
        "",
        f"**休眠与盲测。** 停止摄食与学习 24 个模拟小时，用连续时间解衰减慢权（时间常数 {TAU_W:.0f} h）与能量（泄漏常数 {TAU_E:.0f} h，另扣 {BASAL:.3f}/h）；48 h 独立读出同一休眠轨迹。每次重测只使用匿名打乱顺序的慢权字节和公共测验种子，在全新 Python 进程重新生成读出；旧控制器、RNG、运动率、资格迹及转移表不传递。每个时点在 101 个共同、分层随机的路价差下测量风险路选择率；各试次清空短时运动态且禁学。高于 58% 算风险派，低于 42% 算稳健派，中间及死亡者计未定，保留率分母始终为 16。完整组成长期 HVS 为 {mean('full','training_hvs'):.1%}，成长死亡 {series('full','growth_dead').sum()}/{N*count}，休眠 24 h 后累计死亡 {series('full','h24_dead').sum()}/{N*count}。",
        "冷启动删除了转移表。成功恢复原流派说明慢权本身足以携带这部分路线偏好；它没有检验完整身体是否也在转移表等其他部件中留下记忆。",
        "",
        f"**多峰怎样判。** 将每块 16 个行为分数排序，在两侧各留至少 3 人的切点寻找最大相邻间隙，并除以本块标准差；相等分数间距记零。分别用 8,191 个同样大小的单高斯样本、8,191 个连续均匀样本计算右尾概率。两个参照都低于 0.05 且原始间隙至少 16 个百分点才记为分离世界。这个局部判别描述每块，不是对所有单峰分布的普遍检验；跨块推断使用配对噪声对照。噪声手术用独立高斯数替换成长期末的慢权，逐块精确匹配完整组均值和标准差（最大标准差误差 {gap:.1e}），其后也按慢权休眠衰减。它是持久、未经生长上限截断的扰动，不是每次选择时重抽噪声。",
        "",
        f"**什么条件重要。** 完整相对等方差噪声的行为内间隙差为 {stats['shape_noise']['mean']:.2f}（Holm q={stats['shape_noise']['q']:.3g}）。正反馈和慢权写入对共存指数的两项差分别为 {stats['feedback_shape']['mean']:+.1%}、{stats['allostasis_shape']['mean']:+.1%}。相对恒定需求增益，完整组共存差 {stats['need_shape']['mean']:+.1%}（q={stats['need_shape']['q']:.3g}）。" + ("需求调制在该对照中提高了共存。" if supported("need_shape") else "这项比较没有给出饥饿依赖本身提高共存的证据；不能把关闭整个写入通路的结果归因于饥饿依赖。"),
        "",
        f"**开发反例与解释。** 独立开发块 70617201 中，开场若只计算 6 个运动更新，随后共同天气将所有克隆同步到稳健路；让首个中性路口先松弛 120 次再收获，该开发块形成 6 个稳健、10 个风险个体。这两次开发读数早于账本核对：当时模型估值读取毛收获；正式运行前改为和身体一致的实际净额。正式块事前固定开场 120 次，后续每次 6 次。另在全部 {count} 个正式世界取消最初的微扰，逐块检查末慢权及路线次数，16 个克隆完全同轨。数据测的是预先设计的双稳态竞争回路能否放大微扰并固化为路线流派；这里有两条预设道路，同路的克隆可能行为相同，流派保留与个体唯一身份是两件事。",
    ]
    return "\n".join(result)


def figure(data):
    blocks = data["blocks"]
    colors = ("#16666a", "#9d6828", "#4e637b", "#924968", "#55824d")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1020" height="512" viewBox="0 0 1020 512" role="img" aria-labelledby="title desc">',
           '<title id="title">E1 冷启动后的路线偏好</title>',
           '<desc id="desc">左侧是各条件汇总后的风险选择率分布；右侧是事前指定的首个留出世界逐个克隆的重启前后变化。</desc>',
           '<rect width="1020" height="512" fill="#fbfcfc"/>',
           '<g font-family="Microsoft YaHei, Noto Sans CJK SC, Arial, sans-serif" fill="#182c32">']
    def txt(x, y, content, size=13, anchor="start", color="#182c32", bold=False):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{color}" font-weight="{700 if bold else 400}">{content}</text>')
    def line(x1, y1, x2, y2, color, width=1):
        svg.append(f'<path d="M {x1:.2f} {y1:.2f} L {x2:.2f} {y2:.2f}" stroke="{color}" stroke-width="{width}" fill="none"/>')
    txt(29, 34, "E1  |  同一世界中的路线分化", 22, bold=True)
    txt(29, 61, f"{len(blocks)} 个独立世界，每块 16 个字节级相同的克隆。", 14)
    txt(29, 99, "24 小时冷启动后 · 各条件的行为分布", 16, bold=True)
    txt(598, 99, "首个留出世界 · 每行一个克隆", 16, bold=True)
    txt(598, 121, "空心为重启前，实心为 24 小时后；按初始编号排列。", 12)
    x0, extent = 143, 391
    hist = [np.histogram(np.concatenate([b["arms"][k]["h24"] for b in blocks]), bins=np.linspace(0., 1., 22))[0]
            for k in ARMS]
    hmax = max(int(arr.max()) for arr in hist)
    for i, (k, bars) in enumerate(zip(ARMS, hist)):
        y = 174 + i * 60
        txt(29, y - 8, NAMES[k], 13, color=colors[i], bold=True)
        line(x0, y, x0 + extent, y, "#94a3a5")
        for j, val in enumerate(bars):
            rise = 47. * int(val) / hmax
            svg.append(f'<rect x="{x0+j*extent/21:.1f}" y="{y-rise:.1f}" width="{extent/21-1:.1f}" height="{rise:.1f}" fill="{colors[i]}"/>')
    b = blocks[0]["arms"]["full"]
    rx, rwidth = 641, 337
    for frac in (0., .25, .5, .75, 1.):
        line(rx+frac*rwidth, 132, rx+frac*rwidth, 414, "#dce2e3")
        for start, width in ((x0,extent),(rx,rwidth)):
            txt(start+frac*width, 438, f"{frac:.0%}", 11, "middle")
    for i, (p0, p1) in enumerate(zip(b["pre"], b["h24"])):
        y = 141 + i*17.5
        a, z = rx+p0*rwidth, rx+p1*rwidth
        color = "#a04d48" if p0 > .58 else "#236e77" if p0 < .42 else "#687477"
        txt(rx-14, y+3, str(i+1), 10, "end")
        line(a, y, z, y, color, 2)
        svg.append(f'<circle cx="{a:.2f}" cy="{y}" r="5.5" stroke="{color}" fill="white" stroke-width="1.4"/>')
        svg.append(f'<circle cx="{z:.2f}" cy="{y}" r="2.8" fill="{color}"/>')
    txt(29, 471, "横轴：在同一组道路价格下选择风险路线的比例。", 13)
    txt(29, 494, "左图五行共用频数尺度；每块是否分离单独计算，见表。", 12, color="#4e6268")
    same = sum(x == y for x, y in zip(b["pre"], b["h24"]))
    txt(598, 471, f"右图：{same}/16 个体两次读数完全重合。", 13)
    svg.append("</g></svg>")
    return "\n".join(svg)


if __name__ == "__main__" and sys.argv[1:] == ["--cold"]:
    print(json.dumps(dict(pid=os.getpid(), scores=_cold_process(json.load(sys.stdin)))))
