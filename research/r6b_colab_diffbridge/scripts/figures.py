"""Render the R6B measured results as standalone SVGs using the standard library."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID, RULE = "#18252d", "#4f626d", "#dce5e8", "#a8b8be"
ARM = {
    "m1": ("M1 prefix", "#167b74"), "m2": ("M2 mid-layer", "#ae415a"),
    "fixed": ("Fixed prefix", "#496aae"), "none": ("No body", "#697681"),
    "text": ("Text body", "#936320"),
}


def element(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()})


def txt(svg, x, y, label, size=15, color=INK, weight=400, anchor="start"):
    element(svg, "text", x=x, y=y, fill=color, font_size=size, font_weight=weight,
            text_anchor=anchor).text = str(label)


def line(svg, x1, y1, x2, y2, color=RULE, width=1, dash=None):
    attrs = {"stroke_dasharray": dash} if dash else {}
    element(svg, "line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=color, stroke_width=width, **attrs)


def dot(svg, x, y, color, radius=5):
    element(svg, "circle", cx=x, cy=y, r=radius, fill=color, stroke="white", stroke_width="1")


def figure(w, h, index, title, desc, source):
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width=str(w), height=str(h),
                     viewBox=f"0 0 {w} {h}", role="img",
                     attrib={"aria-labelledby": "title desc", "font-family": "Arial, Helvetica, sans-serif"})
    element(svg, "title", id="title").text = title
    element(svg, "desc", id="desc").text = desc
    element(svg, "metadata").text = source
    element(svg, "rect", width=w, height=h, fill="white")
    txt(svg, 32, 35, f"R6B  /  {index}", 13, MUTED, 700)
    txt(svg, 32, 73, title, 30, INK, 700)
    txt(svg, 32, 101, desc, 15, MUTED)
    line(svg, 32, 120, w - 32, 120)
    line(svg, 32, h - 51, w - 32, h - 51)
    return svg


def finite(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Cannot draw a nonfinite measurement")
    return value


class Scale:
    def __init__(self, values, *, zero=False, symmetric=False, count=5):
        vals = [finite(v) for v in values]
        if zero or symmetric:
            vals.append(0)
        low, high = min(vals), max(vals)
        if symmetric:
            high = max(abs(low), abs(high))
            low = -high
        if low == high:
            pad = max(abs(high) * 0.04, 1e-6)
            low, high = low - pad, high + pad
        rough = (high - low) / count
        unit = 10 ** math.floor(math.log10(rough))
        self.step = next(v * unit for v in (1, 2, 5, 10) if v * unit >= rough * (1 - 1e-10))
        first, last = math.floor(low / self.step + 1e-9), math.ceil(high / self.step - 1e-9)
        self.lo, self.hi = first * self.step, last * self.step
        self.ticks = [i * self.step for i in range(first, last + 1)]

    def pos(self, value, a, b):
        return a + (b - a) * (finite(value) - self.lo) / (self.hi - self.lo)

    def label(self, value):
        if value == 0:
            return "0"
        if abs(value) < 0.0001:
            return f"{value:.1e}"
        decimals = max(0, -math.floor(math.log10(self.step) + 1e-10))
        return f"{value:.{decimals}f}"


def x_grid(svg, scale, x0, x1, y0, y1, zero=False):
    for value in scale.ticks:
        x = scale.pos(value, x0, x1)
        strong = zero and value == 0
        line(svg, x, y0, x, y1, MUTED if strong else GRID, 1.4 if strong else 1, "4 3" if strong else None)
        txt(svg, x, y1 + 24, scale.label(value), 12, MUTED, anchor="middle")


def interval(d):
    values = tuple(finite(d[k]) for k in ("mean", "lo", "hi"))
    if values[1] > values[2]:
        raise ValueError("Reversed confidence interval")
    return values


def estimate(svg, y, scale, x0, x1, triplet, color):
    m, lo, hi = (scale.pos(v, x0, x1) for v in triplet)
    line(svg, lo, y, hi, y, color, 2.6)
    for x in (lo, hi):
        line(svg, x, y - 5, x, y + 5, color, 1.8)
    dot(svg, m, y, color, 5.5)


def number(value, signed=False):
    sign = "+" if signed else ""
    return f"{value:{sign}.2e}" if 0 < abs(value) < 0.0001 else f"{value:{sign}.4f}"


def stats_plots(data, source):
    tasks, boot = data["tasks"], data["bootstrap"]
    if boot["unit"] != "world" or not boot["paired_across_arms_and_seeds"]:
        raise ValueError("Expected paired world-block bootstrap statistics")
    foot = f"{len(data['seeds'])} training seeds  /  {boot['repetitions']:,} paired world-block bootstrap draws  /  95% intervals"
    five = figure(1090, 710, "01   PERFORMANCE", "Five-arm held-out HVS",
                  "Points show the mean across training seeds. The same HVS scale is used for both tasks.", source)
    observed = {(t, a): interval(tasks[t]["arms"][a]["hvs"]) for t in ("T1", "T3") for a in ARM}
    axis = Scale([v for triplet in observed.values() for v in triplet])
    for i, task in enumerate(("T1", "T3")):
        top = 162 + i * 248
        txt(five, 32, top, task, 21, weight=700)
        txt(five, 793, top, "Mean   [95% CI]", 14, MUTED, 700)
        x_grid(five, axis, 215, 738, top + 15, top + 172)
        for j, (arm, (name, color)) in enumerate(ARM.items()):
            y = top + 32 + 31 * j
            txt(five, 32, y + 5, name)
            m, lo, hi = d = observed[task, arm]
            estimate(five, y, axis, 215, 738, d, color)
            txt(five, 793, y + 5, f"{m:.4f}   [{lo:.4f}, {hi:.4f}]", 15)
    txt(five, 32, 687, foot, 13, MUTED)

    paired = figure(1090, 460, "02   MATCHED CONTROL", "Dynamic bridge minus fixed prefix",
                    "Each interval is bootstrapped on paired predictions, using the same test worlds and seeds.", source)
    diffs = {(t, a): interval(tasks[t]["contrasts"][f"{a}-fixed"]["hvs"])
             for t in ("T1", "T3") for a in ("m1", "m2")}
    ax = Scale([v for d in diffs.values() for v in d], symmetric=True)
    txt(paired, 32, 160, "Task / bridge", 14, MUTED, 700)
    txt(paired, 230, 160, "Difference in HVS", 14, MUTED, 700)
    txt(paired, 792, 160, "Paired difference   [95% CI]", 14, MUTED, 700)
    x_grid(paired, ax, 230, 733, 177, 355, True)
    for j, ((task, arm), d) in enumerate(diffs.items()):
        y = 202 + 42 * j
        txt(paired, 32, y + 5, f"{task}  /  {ARM[arm][0]}")
        estimate(paired, y, ax, 230, 733, d, ARM[arm][1])
        m, lo, hi = d
        txt(paired, 792, y + 5, f"{number(m, True)}   [{number(lo, True)}, {number(hi, True)}]")
    txt(paired, 32, 439, "Positive values favor the dynamic bridge. An interval spanning zero is compatible with no HVS difference.", 13, MUTED)
    return {"five_arm_hvs.svg": five, "paired_vs_fixed.svg": paired}


def drift_plot(data, source):
    prior, summary = data["priors"], data["priors"]["summary"]
    svg = figure(1140, 641, "03   NATIVE LANGUAGE PRIOR", "Language drift at the neutral body",
                 f"T3-trained bridges, seed {data['seed']}. Reference: frozen {data['model']} on identical natural tokens.", source)
    rows = [(corp.upper(), lang.upper(), arm, summary[corp][lang][arm])
            for corp in ("r2b", "r3b") for lang in ("en", "zh") for arm in ("m1", "m2")]
    txt(svg, 32, 162, "Corpus / language", 14, MUTED, 700)
    txt(svg, 178, 162, "Bridge", 14, MUTED, 700)
    for key, title, x0, x1, values_x in (
            ("kl_nats", "KL(base || arm), nats / token", 285, 525, 555),
            ("delta_ppl", "Change in perplexity", 725, 961, 997)):
        nums = [finite(row[3][key]) for row in rows]
        axis = Scale(nums, zero=True, count=4)
        txt(svg, x0, 162, title, 14, MUTED, 700)
        x_grid(svg, axis, x0, x1, 182, 502, True)
        for i, (_, _, arm, _) in enumerate(rows):
            y = 200 + (i // 2) * 83 + (i % 2) * 31
            x = axis.pos(nums[i], x0, x1)
            line(svg, axis.pos(0, x0, x1), y, x, y, ARM[arm][1], 2)
            dot(svg, x, y, ARM[arm][1])
            txt(svg, values_x, y + 5, number(nums[i], signed=(key == "delta_ppl" and nums[i] != 0)))
    for i, (corp, lang, arm, _) in enumerate(rows):
        y = 200 + (i // 2) * 83 + (i % 2) * 31
        if i % 2 == 0:
            txt(svg, 32, y + 5, f"{corp}  /  {lang}", 15, weight=700)
        txt(svg, 178, y + 5, arm.upper(), 15, ARM[arm][1], 700)
    gate = finite(data["protocol"]["mean_kl_gate"])
    txt(svg, 32, 565, f"M2 mean KL < {gate:.0e} in all four groups: {str(prior['mean_kl_pass_all']).upper()}.", 16, weight=700)
    txt(svg, 32, 620, "KL uses the full vocabulary. Perplexity uses matched next-token targets for both models.", 13, MUTED)
    return svg


def line_panel(svg, x0, top, title, xs, series, zero=False):
    left, right, high, low = x0 + 77, x0 + 498, top + 50, top + 192
    axis = Scale([v for _, _, ys in series for v in ys], zero=zero, count=4)
    txt(svg, x0 + 6, top, title, 17, weight=700)
    for val in axis.ticks:
        y = axis.pos(val, low, high)
        line(svg, left, y, right, y, MUTED if zero and val == 0 else GRID, 1,
             "4 3" if zero and val == 0 else None)
        txt(svg, left - 10, y + 4, axis.label(val), 12, MUTED, anchor="end")
    for step in (0, .25, .5, .75, 1):
        x = left + step * (right - left)
        txt(svg, x, low + 21, f"{step:g}", 12, MUTED, anchor="middle")
    for j, (name, color, vals) in enumerate(series):
        coords = [(left + t * (right - left), axis.pos(v, low, high)) for t, v in zip(xs, vals, strict=True)]
        element(svg, "polyline", points=" ".join(f"{x:.4f},{y:.4f}" for x, y in coords),
                stroke=color, stroke_width=2.2, fill="none", stroke_linejoin="round")
        for x, y in coords:
            dot(svg, x, y, color, 3.8)
        lx = x0 + 8 + 178 * j
        line(svg, lx, top + 24, lx + 19, top + 24, color, 2)
        txt(svg, lx + 26, top + 29, name, 13, MUTED)


def scan_plot(data, source):
    scan = data["scan"]
    xs = [finite(point["t"]) for point in scan["points"]]
    if xs != [i / 8 for i in range(9)]:
        raise ValueError("Expected nine predeclared body settings from 0 to 1")
    svg = figure(1140, 750, "04   SOMATIC SCAN", "Nine body settings, one unchanged scenario",
                 f"Frozen native language head with the trained T3 M2 bridge, seed {data['seed']}. Scores use the entire continuation.", source)
    for j, (pos, neg, title) in enumerate((("advance", "rest", "Advance or rest"), ("accept", "decline", "Accept or decline"))):
        x0 = 34 + j * 555
        curves = [[finite(p["phrases"][name]["sum_logp"]) for p in scan["points"]] for name in (pos, neg)]
        line_panel(svg, x0, 160, title + ": log probability (nats)", xs,
                   [(pos.title(), ARM["m1"][1], curves[0]), (neg.title(), ARM["m2"][1], curves[1])])
        reference = finite(scan["contrasts"][f"{pos}_minus_{neg}"]["base"])
        shifts = [a - b - reference for a, b in zip(*curves, strict=True)]
        line_panel(svg, x0, 433, "Change in relative log probability (nats)", xs,
                   [(f"{pos.title()} minus {neg}, relative to base", ARM["fixed"][1], shifts)], True)
    txt(svg, 32, 671, "Horizontal axis: body setting t. Energy and trust rise from 0 to 1; fatigue and alarm fall from 1 to 0.", 15)
    txt(svg, 32, 728, "Dots are the nine measured settings. Lines connect adjacent observations; t = 0.5 is neutral on all four axes.", 13, MUTED)
    return svg


def read(path):
    payload = path.read_bytes()
    return json.loads(payload), f"Input: {path.name}; SHA-256: {hashlib.sha256(payload).hexdigest()}"


def render(results, out, only="all"):
    charts = {}
    if only in ("all", "stats"):
        charts.update(stats_plots(*read(results / "statistics.json")))
    if only in ("all", "language"):
        data, source = read(results / "language_audit.json")
        charts.update({"neutral_drift.svg": drift_plot(data, source), "body_scan.svg": scan_plot(data, source)})
    out.mkdir(parents=True, exist_ok=True)
    for filename, svg in charts.items():
        path = out / filename
        tmp = path.with_suffix(".svg.tmp")
        ET.ElementTree(svg).write(tmp, encoding="utf-8", xml_declaration=True)
        tmp.replace(path)
    return list(charts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    parser.add_argument("--only", choices=("all", "stats", "language"), default="all")
    args = parser.parse_args()
    for name in render(args.results, args.out, args.only):
        print(args.out / name)
