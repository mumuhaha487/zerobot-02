"""E4: two independent CPU learners, a costly anonymous channel, two ecologies."""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import hashlib
import math
import struct
from html import escape

import numpy as np


TRAIN, T, MAPS, PROBES = 4096, 24, 256, 4096
START, CAP, COST, STAKE = .55, 1.10, .004, .10
VARIANTS = ("base", "long")
ECOLOGIES = ("A", "B")
MODES = ("intact", "shuffle", "cut", "mute")


class Row:
    """One categorical decision: fast/slow actor and observed balance-transition model."""

    def __init__(self, k):
        self.k = k
        self.fast = [0.] * k
        self.slow = [0.] * k
        self.up = [0.] * k
        self.down = [0.] * k
        self.n = [0.] * k
        self.avg = 0.
        self.p = [1. / k] * k

    def draw(self, u):
        for a, p in enumerate(self.p[:-1]):
            u -= p
            if u < 0.:
                return a
        return self.k - 1

    def update(self, a, delta, trace):
        # Unit interpolation assigns physical energy transitions to loss/flat/gain.
        d = min(1., max(-1., delta / STAKE))
        err = d - self.avg
        self.avg += .035 * err
        self.up[a] = .98 * self.up[a] + max(0., d)
        self.down[a] = .98 * self.down[a] + max(0., -d)
        self.n[a] = .98 * self.n[a] + 1.
        scores = []
        for j in range(self.k):
            self.fast[j] = .999 * self.fast[j] + .065 * trace * err * ((j == a) - self.p[j])
            self.slow[j] += .055 * (self.fast[j] - self.slow[j])
            outlook = (self.up[j] - self.down[j]) / (4. + self.n[j])
            scores.append(2.4 * self.slow[j] + 1.65 * outlook)
        # Two rate-relaxation updates, initialized afresh; no persistent role offset.
        p = [1. / self.k] * self.k
        for _ in range(2):
            e = [math.exp(s + 3.2 * (q - 1. / self.k)) for s, q in zip(scores, p)]
            total = sum(e)
            p = [v / total for v in e]
        self.p = p

    def state(self):
        return self.fast + self.slow + self.up + self.down + self.n + [self.avg] + self.p


class Clone:
    def __init__(self):
        self.send = [Row(5) for _ in range(2)]
        self.move = [Row(2) for _ in range(10)]

    def fingerprint(self):
        v = [x for r in self.send + self.move for x in r.state()]
        return hashlib.sha256(struct.pack("<" + "d" * len(v), *v)).hexdigest()


def _rng(seed, stream):
    return np.random.default_rng(np.random.SeedSequence([int(seed), 404, stream]))


def _train_tape(seed):
    rng = _rng(seed, 1)
    return list(zip(*[rng.integers(2, size=TRAIN).tolist() for _ in range(3)],
                    *[rng.random(TRAIN).tolist() for _ in range(4)]))


def _train(tape, ecology, variant, can_send=True):
    left, right = Clone(), Clone()
    initial = left.fingerprint()
    assert initial == right.fingerprint()
    credit = math.exp(-2. / (1. if variant == "base" else 8.))
    L = R = START
    updates = [0, 0]
    contact = 0
    broadcasts = 0
    for t, (x, y, coin, u, v, g, h) in enumerate(tape):
        if t % T == 0:
            L = R = START
        alive_l, alive_r = L > 0., R > 0.
        if not (alive_l or alive_r) or (ecology == "B" and not (alive_l and alive_r)):
            continue
        ls, rs = left.send[x], right.send[y]
        m = ls.draw(u) if (can_send and alive_l) else 0
        n = rs.draw(v) if (can_send and alive_r) else 0
        contact += int(alive_l and alive_r)
        broadcasts += (m != 0) + (n != 0)
        lm, rm = left.move[5 * x + n], right.move[5 * y + m]
        a, b = lm.draw(g), rm.draw(h)
        good_l = alive_l and a == (x ^ y)
        good_r = alive_r and b == (x ^ y)
        if ecology == "A":
            delta_l = (.115 if good_r else -.018) if good_l else -.085
            delta_r = (.115 if good_l else -.018) if good_r else -.085
            l2 = min(CAP, max(0., L + delta_l - COST * (m != 0))) if alive_l else 0.
            r2 = min(CAP, max(0., R + delta_r - COST * (n != 0))) if alive_r else 0.
        else:
            win_l = good_l if good_l != good_r else bool(coin)
            transfer = ((STAKE if win_l else -STAKE)
                        - COST * (m != 0) + COST * (n != 0))
            transfer = max(-L, min(R, transfer))
            l2, r2 = L + transfer, R - transfer
        if alive_l:
            if can_send:
                ls.update(m, l2 - L, credit)
            lm.update(a, l2 - L, 1.)
            updates[0] += 1
        if alive_r:
            if can_send:
                rs.update(n, r2 - R, credit)
            rm.update(b, r2 - R, 1.)
            updates[1] += 1
        L, R = l2, r2
    arrays = tuple(np.array([[r.p for r in getattr(c, attr)] for c in (left, right)])
                   for attr in ("send", "move"))
    return arrays, initial, {"update_slots": updates, "both_active": contact,
                             "broadcasts": broadcasts}


def _draw(cdf, idx, u):
    return (u[..., None] >= cdf[idx][..., :-1]).sum(axis=-1)


def _mi(x, m, mask=None):
    if mask is not None:
        x, m = x[mask], m[mask]
    if not x.size:
        return 0.
    joint = np.bincount(x * 5 + m, minlength=10).reshape(2, 5) / x.size
    independent = joint.sum(0)[None, :] * joint.sum(1)[:, None]
    ok = joint > 0
    return float(np.sum(joint[ok] * np.log2(joint[ok] / independent[ok])))


def _panel(seed, policies, eco):
    send, move = policies
    rng = _rng(seed, 3)
    x = rng.integers(2, size=(2, PROBES))
    u, w = rng.random((2, 2, PROBES))
    role = np.arange(2)[:, None]
    m = _draw(send.cumsum(-1), (role, x), u)
    shifted = np.empty_like(m)
    for j in range(2):
        order = rng.permutation(PROBES)
        shifted[j, order] = m[j, np.roll(order, 1)]
    full = [_mi(x[j], m[j]) for j in range(2)]
    null = [_mi(x[j], shifted[j]) for j in range(2)]
    spoken = [_mi(x[j], m[j], m[j] != 0) for j in range(2)]
    gate = [_mi(x[j], (m[j] != 0).astype(int)) for j in range(2)]
    rates = (m != 0).mean(1)
    halves = (m != 0).reshape(2, 2, PROBES // 2).mean(2)
    sender = 0 if halves[0, 0] >= halves[1, 0] else 1
    correct = x[0] ^ x[1]
    ore_mi = [_mi(correct, m[j]) for j in range(2)]
    conditional = [sum(float(np.mean(x[1-j] == b)) * _mi(correct, m[j], x[1-j] == b)
                       for b in (0, 1)) for j in range(2)]
    # One-slot causal probe. Replacing only my outgoing token holds the other
    # message and both motor random draws fixed; charge the actual saved fee.
    routes = move.cumsum(-1)
    normal = _draw(routes, (role, 5 * x + m[::-1]), w) == correct
    blind = _draw(routes, (role, 5 * x), w) == correct
    coin = rng.integers(2, size=PROBES).astype(bool)
    private, changed = [], []
    for j in range(2):
        mine, other, censored = normal[j], normal[1-j], blind[1-j]
        if eco == "A":
            g = np.where(mine, np.where(other, .115, -.018), -.085)
            h = np.where(mine, np.where(censored, .115, -.018), -.085)
        else:
            tie = coin if j == 0 else ~coin
            g = np.where(np.where(mine != other, mine, tie), STAKE, -STAKE)
            h = np.where(np.where(mine != censored, mine, tie), STAKE, -STAKE)
        private.append(float((g - h - COST * (m[j] != 0)).mean()))
        changed.append(float(np.mean(other != censored)))
    return {"mi": float(np.mean(full)), "null_mi": float(np.mean(null)),
            "ore_mi": float(np.mean(ore_mi)), "conditional_mi": float(np.mean(conditional)),
            "spoken_mi": float(np.mean(spoken)), "gate_mi": float(np.mean(gate)),
            "silence": float(1. - rates.mean()), "send_rates": rates.tolist(),
            "role_gap": float(halves[sender, 1] - halves[1-sender, 1]),
            "private_gain": float(np.mean(private)), "changed": float(np.mean(changed)),
            "mi_by_sender": full,
            "send_p": send.tolist(), "move_p1": move[:, :, 1].tolist()}


def _world_tape(seed):
    rng = _rng(seed, 2)
    return (rng.integers(2, size=(T, 2, MAPS)), rng.random((T, 2, MAPS)),
            rng.random((T, 2, MAPS)), rng.integers(2, size=(T, MAPS)).astype(bool),
            np.array([[rng.permutation(MAPS) for _ in range(2)] for _ in range(T)]))


def _world(tape, policies, ecology, mode):
    cues, us, ua, coins, perm = tape
    send, move = (v.cumsum(-1) for v in policies)
    E = np.full((2, MAPS), START)
    role = np.arange(2)[:, None]
    healthy = np.zeros(2, dtype=int)
    ledger_error = 0.
    singleton_slots = 0
    for t in range(T):
        x = cues[t]
        alive = E > 0.
        pairs = alive.all(0)
        acting = alive if ecology == "A" else np.broadcast_to(pairs, E.shape)
        m = np.where(acting, _draw(send, (role, x), us[t]), 0)
        if mode == "mute":
            m.fill(0)
        wire = np.where(pairs, m, 0)
        if mode == "shuffle":
            for j in range(2):
                order = perm[t, j]
                order = order[pairs[order]]
                if order.size > 1:
                    wire[j, order] = m[j, np.roll(order, 1)]
                elif order.size == 1:
                    singleton_slots += 1
        elif mode == "cut":
            wire.fill(0)
        a = _draw(move, (role, 5 * x + wire[::-1]), ua[t])
        good = (a == (x[0] ^ x[1])) & acting
        if ecology == "A":
            delta = np.where(good, np.where(good[::-1], .115, -.018), -.085)
            E = np.where(alive, np.clip(E + delta - COST * (m != 0), 0., CAP), 0.)
        else:
            win = np.where(good[0] != good[1], good[0], coins[t])
            flow = np.where(win, STAKE, -STAKE) - COST * (m[0] != 0) + COST * (m[1] != 0)
            flow = np.where(pairs, np.clip(flow, -E[0], E[1]), 0.)
            E[0] += flow
            E[1] -= flow
            ledger_error = max(ledger_error, float(np.max(np.abs(E.sum(0) - 2 * START))))
        healthy += ((E > 0.) & (E >= .32)).sum(1)
    hvs = healthy / (MAPS * T)
    return {"hvs": float(hvs.mean()), "hvs_by_body": hvs.tolist(),
            "alive_end": float((E > 0.).mean()), "ledger_error": ledger_error,
            "singleton_slots": singleton_slots}


def _diffs(b):
    out = {}
    for v in VARIANTS:
        A, B = b[v]["A"], b[v]["B"]
        out[v + "_mi"] = A["panel"]["mi"] - A["panel"]["null_mi"]
        for c in ("shuffle", "cut", "mute", "chronic"):
            out[v + "_" + c] = A["intact"]["hvs"] - A[c]["hvs"]
        out[v + "_silence"] = B["panel"]["silence"] - A["panel"]["silence"]
    out["long_gain"] = out["long_shuffle"] - out["base_shuffle"]
    out["long_role"] = b["long"]["B"]["panel"]["role_gap"] - b["long"]["A"]["panel"]["role_gap"]
    return out


def run(seeds: list[int]) -> dict:
    blocks = []
    for s in seeds:
        tape, world = _train_tape(s), _world_tape(s)
        b = {"seed": int(s)}
        for v in VARIANTS:
            b[v] = {}
            for ec in ECOLOGIES:
                policies, initial, opportunities = _train(tape, ec, v)
                muted, initial_muted, muted_opportunities = _train(tape, ec, v, can_send=False)
                assert initial == initial_muted and muted_opportunities["broadcasts"] == 0
                b["initial_hash"] = initial
                r = {m: _world(world, policies, ec, m) for m in MODES}
                r["chronic"] = _world(world, muted, ec, "mute")
                assert all(z["ledger_error"] < 1.e-12 for z in r.values())
                r["panel"] = _panel(s, policies, ec)
                r["training"] = {"intact": opportunities, "chronic": muted_opportunities}
                b[v][ec] = r
        for ec in ECOLOGIES:
            assert b["base"][ec]["chronic"] == b["long"][ec]["chronic"]
        blocks.append(b)
    labels = {}
    for v, name in zip(VARIANTS, ("原版", "长迹")):
        for key, label in (("mi", "互惠：真实减打乱互信息（bit）"),
                           ("shuffle", "互惠：正常减打乱 HVS"),
                           ("cut", "互惠：正常减切断 HVS"),
                           ("mute", "互惠：正常减临时禁发免收费 HVS"),
                           ("chronic", "互惠：正常减从出生禁发的独立适应组 HVS"),
                           ("silence", "沉默率：竞争减互惠")):
            labels[v + "_" + key] = name + "，" + label
    labels.update(long_gain="长迹减原版：互惠正常相对打乱的 HVS 增益",
                  long_role="长迹，两人发送率差异的复现幅：竞争减互惠")
    rows = [_diffs(b) for b in blocks]
    return {"blocks": blocks, "tests": [{"key": "e4_" + k, "label": lab,
             "diffs": [row[k] for row in rows]} for k, lab in labels.items()],
            "config": {"train_slots": TRAIN, "horizon": T, "maps": MAPS, "panel": PROBES,
                       "signal_cost": COST, "initial_energy": START, "stake": STAKE,
                       "trace_tau": [1., 8.], "closure_error_max": 1.e-12}}


def _metric(b, v, ec, k):
    z = b[v][ec]
    if k in MODES or k == "chronic":
        return z[k]["hvs"]
    if k == "gain":
        return z["intact"]["hvs"] - z["shuffle"]["hvs"]
    if k == "excess":
        return z["panel"]["mi"] - z["panel"]["null_mi"]
    if k in ("intact_updates", "chronic_updates"):
        return sum(z["training"][k.split("_")[0]]["update_slots"]) / 2
    return z["panel"][k]


def report(data, stats) -> str:
    bs = data["blocks"]
    n = len(bs)

    def avg(v, e, k):
        return sum(_metric(b, v, e, k) for b in bs) / n

    def st(k):
        return stats["e4_" + k]

    def supported(k):
        return st(k)["q"] < .05 and st(k)["lo"] > 0

    def fmt(k, factor=1):
        s = st(k)
        return (f'{factor*s["mean"]:+.4f} [{factor*s["lo"]:+.4f}, {factor*s["hi"]:+.4f}]'
                f'，q={s["q"]:.3g}')

    out = [
        "## E4｜两位克隆能否靠自己的生存账本学会交流？",
        "",
        "两人同时各看一个独立公平比特；两个读数相同，富矿在左，否则在右。任何一人只看自己的读数，猜中率都是一半。每人可以保持沉默，或发四种等价、无词义的符号之一，然后依据自己的读数及对方来信选择矿位。双方都能发、都能听；策略没有编号、生态标签、对手读数、对手奖励或富矿真值。表中互信息用对方所缺的这半条线索计算；在给定对方读数时，它与富矿位置一一对应。",
        "",
        f"每个块从同一初生状态（SHA-256 前 12 位：{bs[0]['initial_hash'][:12]}）复制两份独立存储。每对成长 {TRAIN:,} 个时步；每 {T} 步从 0.55 能量重新开始一张地图，保留各自学到的权重。回合内死亡不复活。A 中，双方都猜中各得 +0.115；只有自己猜中扣 0.018，自己猜错扣 0.085。发声另扣 0.004。B 中，两人争同一份 0.10 的储备：只有一人猜对就归他，同对同错则公平掷币。胜者的收益来自败者的等额损失，发声费用也转给对手；转移受可用余额限制。一旦一人出局，赢家保留余额到观察窗末。每一步的总能量守恒都由程序核对。",
        "",
        "身体把自己本步实际余额变化截到 [−0.10, +0.10] 后按比例归一化，与该状态历史均值之差调制已选动作的资格迹，快权慢慢固化。另一路只统计自己的观测、动作到损失／持平／获益的经验转移；慢权与估计的下一步净值共同驱动两轮竞争。两条通路均从对称参数开始。原版中，发声到结算隔两个微时步，资格剩 exp(−2)；唯一改动把时间常数从 1 延至 8，资格剩 exp(−2/8)。环境、行为预算、奖励、模型、接收端与随机数不变。两个版本在留出运行前一同固定；长迹没有提供关于别人或符号的新信息。",
        "",
        f"冻结后，同一对身体在 {MAPS} 张新地图上各过 {T} 步。正常、打乱、切断、禁发四臂共用线索、掷币和动作随机数。打乱时，仅在同一步双方仍活的独立地图间，对每个发端做无固定点的随机循环替换；精确保留该发端当下的符号及沉默数量，不挪用前后时刻或死者信息。只剩一张完整地图时保持原样。切断只改到达的消息，发送费仍扣；禁发连费用一并取消。HVS 是全观察窗内活着且能量 ≥0.32 的时步比例，先按人计、再取两人的均值。",
        "",
        f"另设一对从出生起就禁发的克隆。它们在同一成长事件表上用足相同的 {TRAIN:,} 个计划时步，发端封闭且不收费，自主学习原来的采集动作；随后冻结并在同一批新地图上继续禁发。它检验从未有过通信的身体能否学出替代策略。原版和长迹在这一对照中都没有发声学习，运行结果应逐块相同。",
        "",
        f"另取 {PROBES:,} 次全员存活、余额一致的独立接触，用每个发端自己的私有读数与输出算互信息（含沉默，第五种输出），再平均两端。块内打乱保持符号边际，抵消有限样本互信息的正偏。两端分开算，避免不同双体自行选择不同符号时互相抵消。角色差先用一半样本选更常发送的一人，再在另一半测其发送率优势。它量出稳定的发送量差，不给个体贴上职业。",
        "",
        "| 版本／生态 | 私有线索 MI（bit） | 打乱 MI（bit） | 沉默率 | 正常 HVS | 打乱 HVS | 切断 HVS | 临时禁发 HVS | 自小禁发 HVS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for v, name in zip(VARIANTS, ("原版", "长迹")):
        for ec in ECOLOGIES:
            vals = [avg(v, ec, k) for k in ("mi", "null_mi", "silence", *MODES, "chronic")]
            out.append(f"| {name}／{ec} | {vals[0]:.4f} | {vals[1]:.4f} | {vals[2]:.1%} | "
                       + " | ".join(f"{a:.4f}" for a in vals[3:]) + " |")
    out += ["", f"单独拿消息猜最终矿位：A 原版／长迹的无条件 I(消息;矿位) 是 {avg('base','A','ore_mi'):.4f}／{avg('long','A','ore_mi'):.4f} bit；给定接收者自己的读数，I(消息;矿位｜接收者读数) 是 {avg('base','A','conditional_mi'):.4f}／{avg('long','A','conditional_mi'):.4f} bit。异或生态中，单端发端从未看见整个矿位，故前一个总体值按构造为零。这里能检验的是通信是否补上接收者缺失的线索，不能据此宣称发出了直接标注富矿的信号。",
            "", f"死亡会减少有效训练。原版每人实际更新采集策略的平均次数：A {avg('base','A','intact_updates'):.0f}、B {avg('base','B','intact_updates'):.0f}；长迹 A {avg('long','A','intact_updates'):.0f}、B {avg('long','B','intact_updates'):.0f}；自小禁发 A {avg('base','A','chronic_updates'):.0f}、B {avg('base','B','chronic_updates'):.0f}，每项上限均为 {TRAIN:,}。A 中幸存者继续采集；B 中单方出局后不再争夺。跨生态的沉默差包含两种生态造成的这部分训练经历差。",
            "", "| 预先指定的比较 | 块均差 [95% CI]，Holm q |",
            "|---|---:|"]
    for test in data["tests"]:
        key = test["key"][3:]
        out.append(f'| {test["label"]} | {fmt(key)} |')
    out += ["", "**通信是否对存活有用。**"]
    for v, name in zip(VARIANTS, ("原版", "长迹")):
        i, h, c, m = [supported(v + "_" + k) for k in ("mi", "shuffle", "cut", "mute")]
        positives = sum(b[v]["A"]["intact"]["hvs"] > b[v]["A"]["shuffle"]["hvs"] for b in bs)
        if i and h and c:
            verdict = "真实消息可解码，且正常通道相对打乱和切断都提升 HVS；支持本生态里的功能性协议。"
        elif i and not h:
            verdict = "发送内容能透露私有线索，但正确投递相对打乱的生存收益未通过判据；不能把编码当成有效合作。"
        else:
            verdict = "真实减打乱 MI、正常减打乱 HVS、正常减切断 HVS 没有同时通过判据，功能性协议未获完整支持。"
        out.append(f"- {name}：{verdict}正常 HVS 超过打乱的有 {positives}/{n} 块。"
                   + ("连同实际发送费，相对临时禁发也获益。" if m else "相对临时禁发的付费净收益未通过判据。")
                   + ("正常组也胜过从出生禁发、独立学习采集的双体。" if supported(v + "_chronic")
                      else "正常组相对从出生禁发、独立学习采集的双体没有通过优势判据。"))
    out += ["", "**信用到底传到了哪里。** 以下是冻结诊断，不另作显著性判定。独立探针只把一个发端的消息改成沉默，另一方向、地图与动作随机数不变，记录接收者是否改选，以及发端保留原消息（含发送费）相对不发送的单步能量差。",
            "", "| 版本／生态 | 是否开口的 MI | 只看有声时的符号 MI | 接收者改选 | 发端单步净能量差 | 两半复现的发送率差 |",
            "|---|---:|---:|---:|---:|---:|"]
    for v, name in zip(VARIANTS, ("原版", "长迹")):
        for ec in ECOLOGIES:
            vals = [avg(v, ec, k) for k in ("gate_mi", "spoken_mi", "changed", "private_gain", "role_gap")]
            out.append(f"| {name}／{ec} | {vals[0]:.4f} | {vals[1]:.4f} | {vals[2]:.1%} | "
                       f"{vals[3]:+.5f} | {vals[4]:.1%} |")
    gain = avg("long", "A", "private_gain")
    strict = max(b[v]["B"][m]["ledger_error"] for b in bs for v in VARIANTS for m in (*MODES, "chronic"))
    single = sum(b[v][ec]["shuffle"]["singleton_slots"] for b in bs for v in VARIANTS for ec in ECOLOGIES)
    out += ["",
            (f"在互惠生态，延长资格迹后的发端单步收益是 {gain:+.5f}。"
             + ("发端平均能从同伴的改选中收回费用。" if gain > 0. else
                "原样投递平均没有给发端挣回发送费。")
             + "长迹减原版的正常对打乱 HVS 增益为 " + fmt("long_gain") + "。"
             + ("这次改动提高了通道的生存收益。" if supported("long_gain") else
                "这次改动没有显示稳定的额外生存收益。")
             + "符号到结算的延迟固定；在这个实现中，延长资格迹等价于把发端行动策略的有效学习率乘以 exp(1.75)≈5.75。因此无法把差异特异地归因于更长的延迟信用窗口。"),
            "",
            "开局最难的一步是：同伴尚未按照收到的符号改变矿位时，发送者先付费用，却几乎得不到与那个符号有关的回报。接收者也必须在发送规则仍变化时学会解码。这里直接测了对方是否改选和发端自己的物理净收益；两者有助于定位环节，不单独证明某一个学习瓶颈是唯一原因。",
            "",
            (("长迹下，竞争体比互惠体更常沉默。" if supported("long_silence") else
              "长迹下，没有证据支持竞争比互惠更常沉默。")
             + ("竞争下两人间可复现的发送率差也更大。" if supported("long_role") else
                "竞争下两人间可复现的发送率差并未显著变大。")
             + "双体都具备同样的发讯和采集动作；发送量不等不足以证明职业分工。"
             + f"竞争账本最大守恒误差 {strict:.2g}；打乱时只有一张完整地图的发端时隙合计 {single}。"),
            "", "这里的可迁移部件是匿名符号端口、实际发送费，以及对冻结收发双方的配对干预。把它接到更大模型时，也应同时记录消息是否可解码、对方是否改变行动、发送者是否挣回成本及两人的生存结果。"]
    return "\n".join(out)


def figure(data) -> str:
    bs = data["blocks"]
    colors = ["#00746d", "#a0472c", "#265d9a", "#855a12"]
    groups = [(v, e) for v in VARIANTS for e in ECOLOGIES]
    xs = [88, 183, 278, 373]
    W, H = 930, 590
    el = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc">',
          '<title id="title">双体通信：符号携带的信息与生存结果</title>',
          '<desc id="desc">每点为一独立双体种子块，黑横线为组均值。四幅图依次呈现超额互信息、正常通道减打乱的 HVS、沉默率和跨样本复现的发送率差。</desc>',
          '<rect width="100%" height="100%" fill="#ffffff"/>',
          '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#192c2e">']

    def txt(x, y, s, size=13, anchor="start", bold=False):
        weight = ' font-weight="bold"' if bold else ''
        el.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}"{weight}>{escape(str(s))}</text>')

    txt(22, 32, "E4  同一初生体，在互惠 A 和竞争 B 中学到什么？", 22, bold=True)
    txt(22, 56, f"每点是一对克隆的独立种子块；横线为均值。两版共用地图与动作随机数，每组 n={len(bs)}。", 14)
    for q, (name, k) in enumerate((("真实减打乱互信息（bit）", "excess"),
                                   ("正常减打乱 HVS（比例差）", "gain"),
                                   ("沉默率", "silence"),
                                   ("发送角色差（验证半样本）", "role_gap"))):
        offx, offy = (q % 2) * 460, 80 + (q // 2) * 250
        vals = [[_metric(b, v, e, k) for b in bs] for v, e in groups]
        flat = [a for row in vals for a in row]
        if k == "silence":
            lo, hi = 0., 1.
        else:
            floor = .005 if k != "role_gap" else .02
            lo, hi = min([0.] + flat), max([floor] + flat)
            delta = max(hi-lo, floor)
            lo -= .06 * delta
            hi += .06 * delta
        top, bot = offy + 26, offy + 190
        y = lambda a: bot - (a-lo) / (hi-lo) * (bot-top)
        txt(offx+22, offy+6, name, 16, bold=True)
        for tick in sorted({lo, hi, 0., (lo+hi)/2}):
            ht = y(tick)
            el.append(f'<line x1="{offx+57}" x2="{offx+434}" y1="{ht:.1f}" y2="{ht:.1f}" stroke="#c8d2d1"/>')
            if tick != lo or abs(y(lo)-y(0)) > 14 or lo == 0:
                txt(offx+52, ht+4, f"{tick:.2f}", 11, "end")
        for j, row in enumerate(vals):
            cx = offx + xs[j]
            for i, value in enumerate(row):
                xj = cx + ((i * 11) % 23 - 11) * .95
                el.append(f'<circle cx="{xj:.1f}" cy="{y(value):.1f}" r="2.6" fill="{colors[j]}" opacity=".61"/>')
            ym = y(sum(row)/len(row))
            el.append(f'<line x1="{cx-15}" x2="{cx+15}" y1="{ym:.1f}" y2="{ym:.1f}" stroke="#162b2b" stroke-width="2.4"/>')
            txt(cx, bot+23, ("原版 A","原版 B","长迹 A","长迹 B")[j], 12, "middle")
    el.append("</g></svg>")
    return "\n".join(el)
