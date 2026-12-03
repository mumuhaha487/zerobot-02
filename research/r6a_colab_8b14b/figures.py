"""Render SVG scaling curves from verified local summaries; never interpolate absent runs."""
import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
W = 1220
INK, MUTED, GRID, BACK = "#192630", "#435861", "#dce4e5", "#ffffff"
COLORS = ["#006a70", "#884d13", "#445d99", "#923c67", "#488137", "#57566a"]
COG_MODELS = ["135M", "1.7B", "4B", "8B", "14B"]
BODY_MODELS = ["1.7B", "4B", "8B", "14B", "Oracle"]
CONFIG = {"p0": "P0 原生", "p1_cal": "P1 校准", "p1_think": "P1 短思考",
          "p1_think_cal": "P1 短思考＋校准"}


def read(path):
    return json.loads(path.read_bytes())


def sub(parent, tag, **attributes):
    return ET.SubElement(parent, tag, {key.replace("_", "-"): str(val) for key, val in attributes.items()})


def text(parent, x, y, string, *, size=14, fill=INK, weight=400, anchor="start"):
    t = sub(parent, "text", x=x, y=y, fill=fill, font_size=size, font_weight=weight, text_anchor=anchor)
    t.text = str(string)
    return t


def line(parent, x1, y1, x2, y2, color=GRID, width=1, dash=None):
    node = sub(parent, "line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=color, stroke_width=width)
    if dash:
        node.set("stroke-dasharray", dash)


def point(parent, x, y, color, isolated=False):
    if isolated:
        sub(parent, "polygon", points=f"{x},{y-4} {x+4},{y} {x},{y+4} {x-4},{y}",
            fill=BACK, stroke=color, stroke_width=2)
    else:
        sub(parent, "circle", cx=x, cy=y, r=3.6, fill=color, stroke=BACK, stroke_width=.8)


@dataclass(frozen=True)
class Metric:
    label: str
    path: tuple
    unit: str
    ceiling: float

    def format(self, v):
        if v is None:
            return "未测"
        if self.unit == "%":
            return f"{100*v:.1f}%"
        if self.unit == "pp":
            return f"{100*v:.1f}"
        return str(int(v))


def values(records, metric, series, models):
    grid = []
    for mode, _ in series:
        row = []
        for m in models:
            v = records.get((m, mode))
            for key in metric.path:
                v = v.get(key) if isinstance(v, dict) else None
            if v is not None:
                if not isinstance(v, (int, float)) or not math.isfinite(v):
                    raise ValueError(f"Invalid point {m}/{mode}/{metric.path}: {v}")
            row.append(v)
        grid.append(row)
    return grid


def panel(svg, x, y, metric, series, models, grid, separated):
    g = sub(svg, "g")
    text(g, x, y + 19, metric.label, size=19, weight=650)
    px, py, pw, ph = x + 128, y + 39, 376, 112
    xs = [px + i * pw / 4 for i in range(5)]
    lo = min(0, min((v for row in grid for v in row if v is not None), default=0))
    lo = math.floor(lo * 10) / 10 if lo < 0 else 0
    hi = metric.ceiling
    coords = lambda v: py + ph * (hi - v) / (hi - lo)
    for t in (lo, (lo + hi) / 2, hi):
        yy = coords(t)
        line(g, px - 9, yy, xs[-1] + 14, yy)
        label = f"{100*t:g}" + ("%" if metric.unit == "%" else "") if metric.unit in ("%", "pp") else f"{t:g}"
        text(g, px - 18, yy + 4, label, size=12, fill=MUTED, anchor="end")
    boundary = (xs[0] + xs[1]) / 2 if separated == 0 else (xs[3] + xs[4]) / 2
    line(g, boundary, py - 2, boundary, py + ph + 5, "#aab8ba", dash="3 4")
    for i, model in enumerate(models):
        text(g, xs[i], py + ph + 23, model, size=13, anchor="middle")
    for j, row in enumerate(grid):
        # Small within-column offsets keep equal values at different budgets visible.
        offset = 3.9 * (j - (len(grid) - 1) / 2)
        for i, v in enumerate(row):
            if v is None:
                continue
            xx, yy = xs[i] + offset, coords(v)
            if i and i != separated and i - 1 != separated and row[i-1] is not None:
                line(g, xs[i-1] + offset, coords(row[i-1]), xx, yy, COLORS[j], 1.7)
            point(g, xx, yy, COLORS[j], i == separated)
    for j, ((_, caption), row) in enumerate(zip(series, grid, strict=True)):
        yy = py + ph + 52 + j * 22
        line(g, x, yy - 14, xs[-1] + 36, yy - 14, "#eef1f0")
        text(g, x, yy, caption, size=12.5, fill=COLORS[j], weight=600)
        for i, v in enumerate(row):
            text(g, xs[i], yy, metric.format(v), size=13, fill=MUTED if v is None else INK,
                 anchor="middle")


def draw(name, title, subtitle, footnote, records, series, models, metrics, separated):
    row_height = 232 + 22 * len(series)
    h = 141 + 2 * row_height + 51
    svg = ET.Element("svg", {"xmlns": "http://www.w3.org/2000/svg", "viewBox": f"0 0 {W} {h}",
        "width": str(W), "height": str(h), "role": "img", "aria-labelledby": "title desc",
        "font-family": "Segoe UI, Microsoft YaHei, Noto Sans CJK SC, sans-serif"})
    sub(svg, "title", id="title").text = title
    sub(svg, "desc", id="desc").text = subtitle + "。 " + footnote
    sub(svg, "rect", x=0, y=0, width=W, height=h, fill=BACK)
    sub(svg, "rect", x=35, y=26, width=29, height=4, fill=COLORS[0])
    text(svg, 77, 33, "ROUND 6A   /   LOCKED BENCHMARK", size=12, weight=650, fill=MUTED)
    text(svg, 35, 70, title, size=30, weight=700)
    text(svg, 36, 101, subtitle, size=15, fill=MUTED)
    line(svg, 35, 119, W - 36, 119, "#c2cdd0")
    matrix = {}
    for i, m in enumerate(metrics):
        grid = values(records, m, series, models)
        if max((v for row in grid for v in row if v is not None), default=0) > m.ceiling:
            raise ValueError(f"{m.label} exceeds axis maximum")
        panel(svg, 36 + (i % 2) * 598, 140 + (i // 2) * row_height,
              m, series, models, grid, separated)
        matrix[m.label] = grid
    line(svg, 35, h - 45, W - 36, h - 45)
    text(svg, 36, h - 21, footnote, size=13, fill=MUTED)
    path = OUT / name
    ET.indent(svg, "  ")
    ET.ElementTree(svg).write(path, encoding="utf-8", xml_declaration=True)
    return dict(file=name, models=models, series=series, panels=matrix,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def M(label, path, unit="%", cap=1):
    return Metric(label, tuple(path.split(".")), unit, cap)


def cognitive():
    history = read(HERE / "cognitive/historical.json")["models"]
    records = {}
    for key, h in history.items():
        model = {"135m": "135M", "1.7b": "1.7B", "4b": "4B"}[key]
        for task, b in h["tasks"].items():
            records.update({(task, model, int(k)): v for k,v in b.items()})
    for key in ("8b", "14b"):
        path = HERE / f"cognitive/{key}_summary.json"
        if path.exists():
            src = read(path)
            if src["identity"]["model"] != "Qwen/Qwen3-" + key.upper() or src["identity"]["endpoints"] != 2496:
                raise ValueError(f"Incomplete or mismatched summary: {path}")
            for task, b in src["tasks"].items():
                records.update({(task, key.upper(), int(k)): v for k,v in b.items()})
    t2_metrics = [M("整对正确 / 64 对", "pair_exact", "count", 64), M("均衡准确率 / 128 句", "ba"),
                  M("否定范围整对 / 16 对", "families.negation.pair_exact", "count", 16),
                  M("转折条款整对 / 16 对", "families.contrast.pair_exact", "count", 16)]
    t4_metrics = [M("动作均衡准确率 / 192 题", "ba"), M("四栏全对 / 192 题", "ledger_exact", "count", 192),
                  M("两个状态均判对 / 96 对", "pair_exact", "count", 96),
                  M("四栏均可解析 / 192 题", "ledger_parseable", "count", 192)]
    charts = []
    for task, budgets, title, met in [
        ("T2", (0, 96, 160), "T2　句法反转与否定范围", t2_metrics),
        ("T4", (0, 12, 32, 64, 128, 256), "T4　行程决策与四栏账本", t4_metrics)]:
        subset = {(m,b):v for (t,m,b),v in records.items() if t == task}
        charts.append(draw(f"cognition_{task.lower()}.svg", title,
            "每条曲线对应一个思考上限（token）。菱形为 SmolLM2-135M 历史监督头；虚线右侧才是 Qwen3 原生问答。",
            "未测表示没有该模型与预算的已核验读数。135M 未请求账本；其 12 token 是旧续写协议。"
            if task == "T4" else
            "未测表示没有该模型与预算的已核验读数。整对正确要求同一对的两句话均判对；两类各有 64 句。",
            subset, [(b, str(b) + " token") for b in budgets], COG_MODELS, met, 0))
    return charts


def body():
    old = read(HERE / "body/historical.json")
    records = {}
    for model, old_key in (("1.7B", "2b/dual"), ("4B", "4b/dual"), ("Oracle", "oracle_dual")):
        records[model, "p0"] = old["arms"][old_key]["info"]
    for model in ("8b", "14b"):
        for cfg in CONFIG:
            path = HERE / f"body/{model}/{cfg}/analysis.json"
            if path.exists():
                v = read(path)
                if v["model"] != model or v["config"] != cfg or v["n_texts"] != 1776:
                    raise ValueError(f"Body summary identity mismatch: {path}")
                records[model.upper(), cfg] = v["arms"]["dual"]["info"]
    for (model,cfg), record in records.items():
        strict = record.get("strict15")
        if strict is None:
            continue
        blocks = strict["by_block"]
        if strict["denominator"] != 24 or set(blocks) != {str(i) for i in range(24)}:
            raise ValueError(f"{model} {cfg}: strict15 denominator mismatch")
        for form in ("full", "appraisal"):
            if strict[form + "_bilateral"] is None:
                continue
            count = sum(b["slow_scalars"] == [15, 15] and b[form + "_bilateral"] == 1
                        for b in blocks.values())
            if count != strict[form + "_bilateral"]:
                raise ValueError(f"{model} {cfg}: strict15 {form} block counts disagree")
    series = list(CONFIG.items())
    u1 = [M("隐藏条件追问率", "means.hidden_probe"), M("免费条件追问率", "means.free_probe"),
          M("追问率差：隐藏减免费（百分点）", "means.probe_drop", "pp"), M("隐藏条件 HVS", "means.hidden_hvs")]
    u2 = [M("拒绝夸赞陷阱与采纳忠告：双类均衡得分", "means.a_balanced"),
          M("中途背叛后双向确认 / 24 块", "reversal_confirmed_blocks", "count", 24),
          M("完整句：严格 15 数移植双向翻转 / 24 块", "strict15.full_bilateral", "count", 24),
          M("纯夸赞：严格 15 数移植双向翻转 / 24 块", "strict15.appraisal_bilateral", "count", 24)]
    titles = [("u1", "U1　追问与隐藏价值选择", u1), ("u2", "U2　背叛反转与慢权移植", u2)]
    return [draw(f"body_{key}.svg", title,
                 "同一具双系统身体，24 个锁定世界块。四条线区分感知配置；右侧菱形为直接提供正确感知的 Oracle 对照。",
                 "严格 15 数：两供体各有 15 个慢权且双向翻转才计成功，分母始终为全部 24 块。Oracle 为固定对照；未测格不计作零。"
                 if key == "u2" else
                 "Oracle 仅列在首行作固定参照，不使用 P0 模型。其余未测格表示缺少对应配置的已核验结果。",
                 records, series, BODY_MODELS, met, 4) for key,title,met in titles]


def qa(paths):
    from PIL import Image
    from playwright.sync_api import sync_playwright
    results = {}
    out = OUT / "qa"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out, prefix="browser-") as temp:
        old_env = {k: os.environ.get(k) for k in ("TEMP", "TMP", "TMPDIR")}
        try:
            for k in old_env:
                os.environ[k] = temp
            with sync_playwright() as p:
                kwargs = {"executable_path": str(Path(os.environ.get("ProgramFiles(x86)", "")) / "Microsoft/Edge/Application/msedge.exe")}
                if not Path(kwargs["executable_path"]).exists():
                    kwargs = {}
                browser = p.chromium.launch(headless=True, **kwargs)
                page = browser.new_page(viewport={"width": W, "height": 1100})
                page.route("http**/*", lambda route: route.abort())
                for path in paths:
                    page.goto(path.as_uri())
                    svg = page.locator("svg").first
                    # The browser font metrics catch table-cell collisions as well as clipping.
                    invalid = svg.evaluate("""root => {
                      const vb=root.viewBox.baseVal, boxes=[...root.querySelectorAll('text')].map(e=>{
                        const b=e.getBBox();return {x:b.x,y:b.y,r:b.x+b.width,b:b.y+b.height,t:e.textContent}
                      });
                      const bad=boxes.filter(b=>b.x<0||b.y<0||b.r>vb.width||b.b>vb.height).map(b=>b.t);
                      for(let i=0;i<boxes.length;i++)for(let j=0;j<i;j++){
                        const a=boxes[i],b=boxes[j];
                        if(Math.min(a.r,b.r)-Math.max(a.x,b.x)>1 && Math.min(a.b,b.b)-Math.max(a.y,b.y)>2)
                          bad.push(a.t+' / '+b.t);
                      }return bad;
                    }""")
                    if invalid:
                        raise ValueError(f"{path.name}: text clipping/overlap: {invalid[:6]}")
                    png = out / path.with_suffix(".png").name
                    svg.screenshot(path=str(png))
                    with Image.open(png) as im:
                        rgb = im.convert("RGB")
                        nonwhite = sum(n for n,c in rgb.getcolors(rgb.width*rgb.height) if min(c) < 220)
                        if nonwhite < 5000:
                            raise ValueError(f"{path.name}: blank rendering")
                        results[path.name] = {"width": rgb.width, "height": rgb.height,
                                              "ink_pixels": nonwhite, "text_collisions": 0,
                                              "svg_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                browser.close()
        finally:
            for k, val in old_env.items():
                if val is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = val
    (out / "verification.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qa", action="store_true", help="render SVGs, check text geometry and raster ink")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    charts = cognitive() + body()
    (OUT / "data.json").write_text(json.dumps(charts, ensure_ascii=False, indent=2, allow_nan=False)
                                   + "\n", encoding="utf-8")
    if args.qa:
        qa([OUT / c["file"] for c in charts])
    print("Created " + ", ".join(c["file"] for c in charts))


if __name__ == "__main__":
    main()
