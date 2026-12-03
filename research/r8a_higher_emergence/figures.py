"""Dependency-free, deterministic SVGs from block-level summaries."""

from html import escape


TEAL, ROSE, BLUE, GREY = "#007c75", "#af4461", "#345ea3", "#626d76"
PALETTE = (TEAL, ROSE, BLUE, GREY)
DASH = ("", "7 3", "2 3", "9 3 2 3")


class Figure:
    def __init__(self, number, title, subtitle, height):
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 {height}" '
                      f'width="860" height="{height}" role="img"><title>{escape(title)}</title>'
                      f'<desc>{escape(subtitle)}</desc><rect width="860" height="{height}" fill="#fff"/>'
                      '<g font-family="Segoe UI, Arial, sans-serif" fill="#172a32">']
        self.text(32, 35, "ROUND 8A   /   "+number, 14, color=TEAL, bold=True)
        self.text(32, 72, title, 28, bold=True)
        self.text(32, 101, subtitle, 15, color=GREY)

    def text(self, x, y, value, size=15, anchor="start", color="#172a32", bold=False):
        self.parts.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" '
                          f'font-weight="{650 if bold else 400}" text-anchor="{anchor}" '
                          f'fill="{color}">{escape(str(value))}</text>')

    def line(self, x, y, u, v, color="#d9dfe0", width=1, dash=""):
        self.parts.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{u:.2f}" y2="{v:.2f}" '
                          f'stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash or "none"}"/>')

    def rect(self, x, y, w, h, color):
        self.parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h}" fill="{color}"/>')

    def traces(self, top, label, xs, series, ticks, *, marker=None, interval=0):
        self.text(32, top, label, 18, bold=True)
        left, right, t, bot = 80, 822, top+45, top+191
        xx = lambda x: left+(x-xs[0])/(xs[-1]+interval-xs[0])*(right-left)
        yy = lambda y: bot-y*(bot-t)
        step = min(191, 738 / len(series))
        for j, (name, vals) in enumerate(series):
            k = left+j*step
            self.line(k, top+23, k+24, top+23, PALETTE[j], 3, DASH[j])
            self.text(k+29, top+28, name, 13)
        for v in (0., .25, .5, .75, 1.):
            self.text(left-9, yy(v)+4, f"{v:.2f}", 12, anchor="end", color=GREY)
            self.line(left, yy(v), right, yy(v))
        for x in ticks:
            self.text(xx(x), bot+20, str(x), 13, anchor="middle", color=GREY)
        if marker is not None:
            self.line(xx(marker), t, xx(marker), bot, "#252f34", 1.3, "5 4")
        for j, (_, vals) in enumerate(series):
            assert len(vals) == len(xs)
            if interval:
                for x, v in zip(xs, vals):
                    self.line(xx(x), yy(v), xx(x+interval), yy(v), PALETTE[j], 2.9, DASH[j])
                continue
            for i in range(1, len(xs)):
                if vals[i-1] is not None and vals[i] is not None:
                    self.line(xx(xs[i-1]), yy(vals[i-1]), xx(xs[i]), yy(vals[i]),
                              PALETTE[j], 2.9, DASH[j])

    def bars(self, top, title, rows, first, second, spacing=46):
        self.text(32, top, title, 18, bold=True)
        for j, name in enumerate((first, second)):
            self.rect(220+j*240, top+13, 20, 9, PALETTE[j])
            self.text(246+j*240, top+23, name, 14)
        for i, (name, a, b) in enumerate(rows):
            y = top+44+i*spacing
            self.text(32, y+11, name, 15)
            for j, val in enumerate((a, b)):
                self.rect(221, y+14*j, 510, 9, "#edf1f1")
                self.rect(221, y+14*j, 510*val, 9, PALETTE[j])
                self.text(742, y+9+14*j, f"{val:.1%}", 12, color=PALETTE[j])

    def finish(self, y, note):
        self.line(32, y-22, 828, y-22)
        self.text(32, y, note, 13, color=GREY)
        return "\n".join(self.parts+["</g></svg>"])+"\n"


def make_figures(m, stats):
    out = {}
    s = m["m1"]["summary"]
    f = Figure("M1", "Recruitment and misleading signals",
               "Same learning rule, different physical payoffs. Means across 32 independently raised pairs.", 621)
    rows = [(n, s["cooperation"][a]["hvs_scout"], s["cooperation"][a]["hvs_forager"])
            for n, a in (("Intact", "intact"), ("Cut", "cut"), ("Shuffled", "shuffle"), ("Fixed honest", "honest"))]
    f.bars(140, "Cooperative ecology  /  individual HVS", rows, "Scout", "Forager", 38)
    tr = s["mixed"]["intact"]["trajectory"]
    xs = [v["step"] for v in tr]
    f.traces(346, "Mixed ecology  /  sparse-food checkpoints", xs,
             [(label, [v[k] for v in tr]) for label, k in
              (("False emission", "false_rate"), ("Misled", "misled"), ("Challenge resistance", "resistance"))],
             xs[::6])
    out["m1_signal"] = f.finish(600, "x = adaptation steps. False/misled: all pairs; challenge resistance: pairs with a verified two-sided code.")

    s = m["m2"]["summary"]
    f = Figure("M2", "What changes during one rest period?",
               "16 maps per block, 32 independent blocks. One first choice per map and arm; 32-step HVS.", 565)
    labels = (("Backward replay", "sleep"), ("No replay", "awake"), ("Shuffled order", "order_shuffle"),
              ("Shuffled links", "link_shuffle"), ("Cold restart", "cold_restart"),
              ("Replay + search", "sleep_search"), ("No replay + search", "awake_search"),
              ("4 shuffled sweeps", "shuffle_four"))
    f.bars(141, "Frozen first deployment", [(n, s[a]["first"], s[a]["hvs"]) for n,a in labels],
           "First step to bridge", "Healthy viable steps", 42)
    out["m2_sleep"] = f.finish(540, "Four exits at the start. Search is off unless shown. One sweep = 16 one-step memory updates.")

    c = m["m3"]["curves"]
    xs = list(range(1, 11))
    f = Figure("M3", "What survives the founder?",
               "32 paired worlds. Every newborn starts with empty memory; parents share only public actions.", 658)
    f.traces(140, "Youth HVS after separation  /  by generation", xs,
             [(label, c["hvs"][arm]) for label, arm in (("Intact", "intact"), ("Orphan", "orphan"),
                                                       ("Shuffled", "shuffle"))], xs)
    f.traces(382, "Route tradition  /  probability of choosing route A", xs,
             [(f"Founder on route {k}", c["route_a"][k]) for k in ("A", "B")], xs)
    out["m3_culture"] = f.finish(638, "x = generation. Top: unconditioned founders. Bottom: only founders had restricted early access.")

    c = m["m4"]["curves"]
    f = Figure("M4", "Removing the live motor mirror",
               "Paired continuations in 32 worlds. Intervention at step 0; each point is an 8-step mean.", 653)
    for top, name, field in ((140, "Self-stream forecast error  /  Brier score", "brier"),
                            (382, "Voluntary action differing from greedy choice  /  fraction of all steps", "explore")):
        f.traces(top, name, c["control"]["offset"],
                 [(label, c[arm][field]) for label,arm in (("Sham = control", "sham"),
                    ("Delay 8", "delay"), ("Historical replay", "replay"))], (-64,-32,0,32,64,96,128,160,192),
                 marker=0, interval=8)
    out["m4_boundary"] = f.finish(633, "x = steps from intervention. Equal marginal signal frequencies; the delay and recording change temporal coupling.")
    return out
