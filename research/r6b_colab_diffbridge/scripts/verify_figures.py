"""Check rendered R6B SVGs with headless Edge; keep all artifacts inside this track."""

import argparse
from contextlib import contextmanager
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
import shutil
import xml.etree.ElementTree as ET

from PIL import Image, ImageColor
from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
QA = FIGURES / "qa"
EXPECTED = {
    "five_arm_hvs.svg": (10, "statistics.json"), "paired_vs_fixed.svg": (4, "statistics.json"),
    "neutral_drift.svg": (16, "language_audit.json"), "body_scan.svg": (54, "language_audit.json"),
}
DOM = """() => {
  const root = document.documentElement, bounds = root.getBoundingClientRect();
  const box = b => [b.left, b.top, b.right, b.bottom];
  const select = tag => Array.from(root.querySelectorAll(tag));
  return {
    svg: root.localName, bounds: box(bounds), metadata: select("metadata")[0]?.textContent,
    labels: select("text").map(e => ({text: e.textContent, box: box(e.getBoundingClientRect())})),
    circles: select("circle").map(e => {
      const r = e.getBoundingClientRect();
      return {x: r.x + r.width/2, y: r.y + r.height/2, fill: e.getAttribute("fill")};
    }),
    curves: select("polyline").map(e => Array.from(e.points, p => [p.x, p.y])),
  };
}"""


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


@contextmanager
def private_environment(directory):
    paths = {k: directory / k.lower() for k in (
        "LOCALAPPDATA", "APPDATA", "USERPROFILE", "HOME", "PLAYWRIGHT_BROWSERS_PATH",
    )}
    paths.update({k: directory / "temp" for k in ("TEMP", "TMP", "TMPDIR")})
    for path in paths.values():
        path.mkdir(exist_ok=True)
    old = {k: os.environ.get(k) for k in paths}
    original_tempdir = tempfile.tempdir
    try:
        os.environ.update({k: str(v) for k, v in paths.items()})
        tempfile.tempdir = str(paths["TEMP"])
        yield
    finally:
        tempfile.tempdir = original_tempdir
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def inspect_labels(labels, width, height):
    outside, overlaps = [], []
    for i, label in enumerate(labels):
        left, top, right, bottom = label["box"]
        if (not all(map(math.isfinite, label["box"])) or min(left, top) < -0.1 or
                right > width + 0.1 or bottom > height + 0.1 or left >= right or top >= bottom):
            outside.append(label)
        for other in labels[:i]:
            l2, t2, r2, b2 = other["box"]
            iw, ih = min(right, r2) - max(left, l2), min(bottom, b2) - max(top, t2)
            if iw > 0.75 and ih > 0.75:
                overlaps.append({"labels": [other["text"], label["text"]],
                                 "intersection_px": [round(iw, 2), round(ih, 2)]})
    return outside, overlaps


def inspect_markers(image, circles):
    width, height = image.size
    failures = []
    for i, point in enumerate(circles):
        x, y = point["x"], point["y"]
        if not (0 <= x < width and 0 <= y < height):
            failures.append({"marker": i, "reason": "off-canvas"})
            continue
        cx, cy = round(x), round(y)
        patch = image.crop((max(0, cx - 3), max(0, cy - 3), min(width, cx + 4), min(height, cy + 4)))
        colors = {rgb for _, rgb in patch.getcolors(49)}
        # An overlapping mark on a later curve can physically cover the first.
        candidates = {ImageColor.getrgb(p["fill"]) for p in circles
                      if abs(p["x"] - x) < 5 and abs(p["y"] - y) < 5}
        if not colors.intersection(candidates):
            failures.append({"marker": i, "reason": "no plotted marker color at SVG location",
                             "xy": [round(x, 2), round(y, 2)]})
    return failures


def verify_one(context, file):
    relative = file.relative_to(FIGURES)
    snap = QA / relative.with_suffix(".png")
    snap.parent.mkdir(parents=True, exist_ok=True)
    raw = file.read_bytes()
    xml = ET.fromstring(raw)
    width, height = int(xml.attrib["width"]), int(xml.attrib["height"])
    source_file = ROOT / "results" / relative.parent / EXPECTED[file.name][1]
    page = context.new_page()
    try:
        page.set_viewport_size({"width": width, "height": height})
        page.goto(file.as_uri(), wait_until="load")
        page.evaluate("document.fonts.ready")
        dom = page.evaluate(DOM)
        png = page.screenshot(path=str(snap), scale="css", animations="disabled")
        user_agent = page.evaluate("navigator.userAgent")
    finally:
        page.close()
    outside, overlaps = inspect_labels(dom["labels"], width, height)
    image = Image.open(io.BytesIO(png)).convert("RGB")
    ink = sum(count for count, rgb in image.getcolors(width * height) if min(rgb) < 160)
    marker_failures = inspect_markers(image, dom["circles"])
    source_sha = digest(source_file.read_bytes()) if source_file.exists() else None
    metadata_sha = re.search(r"SHA-256: ([a-f0-9]{64})\b", dom["metadata"] or "")
    curves = dom["curves"]
    if file.name == "body_scan.svg":
        curve_check = len(curves) == 6 and all(
            len(pts) == 9 and all(math.isfinite(v) for pt in pts for v in pt) and
            all(a[0] < b[0] for a, b in zip(pts, pts[1:])) for pts in curves
        )
    else:
        curve_check = not curves
    checks = {
        "standalone_svg": dom["svg"] == "svg" and dom["bounds"] == [0, 0, width, height],
        "source_sha_matches": bool(metadata_sha and metadata_sha[1] == source_sha),
        "nonblank_raster": image.size == (width, height) and ink >= width * height * 0.005,
        "all_text_in_bounds": bool(dom["labels"]) and not outside,
        "no_label_collisions": not overlaps,
        "expected_data_point_count": len(dom["circles"]) == EXPECTED[file.name][0],
        "all_markers_visible": not marker_failures,
        "scan_has_six_nine_point_curves": curve_check,
    }
    return {
        "svg": str(relative.as_posix()), "png": str(snap.relative_to(ROOT).as_posix()),
        "svg_sha256": digest(raw), "png_sha256": digest(png), "source_sha256": source_sha,
        "viewport": [width, height], "ink_pixels": ink, "text_labels": len(dom["labels"]),
        "markers": len(dom["circles"]), "curve_lengths": [len(pts) for pts in curves],
        "outside_text": outside, "overlapping_text": overlaps, "missing_markers": marker_failures,
        "checks": checks, "passed": all(checks.values()), "user_agent": user_agent,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    edge_path = (Path(found) if (found := shutil.which("msedge") or shutil.which("microsoft-edge") or shutil.which("chromium"))
                 else Path(os.environ.get("ProgramFiles(x86)", "")) / "Microsoft/Edge/Application/msedge.exe")
    cli.add_argument("--edge", type=Path, default=edge_path)
    cli.add_argument("--expect", type=int, default=8, help="Expected number of rendered SVGs (8 for final release)")
    args = cli.parse_args()
    files = sorted(p for p in FIGURES.rglob("*.svg") if QA not in p.parents)
    if len(files) != args.expect or not files or any(p.name not in EXPECTED for p in files):
        cli.error(f"Expected {args.expect} R6B SVGs, found {[str(p.relative_to(FIGURES)) for p in files]}")
    if args.expect == 8 and {p.relative_to(FIGURES) for p in files} != {
            Path(group) / name for group in ("", "4b") for name in EXPECTED}:
        cli.error("Final QA requires all four charts for each model")
    if not args.edge.is_file():
        cli.error(f"Edge executable missing: {args.edge}")
    QA.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".figure-qa-", dir=ROOT) as temp:
        temp = Path(temp)
        with private_environment(temp), sync_playwright() as pw:
            context = pw.chromium.launch_persistent_context(
                user_data_dir=str(temp / "edge-profile"), executable_path=str(args.edge),
                headless=True, accept_downloads=False, downloads_path=str(temp / "downloads"),
                device_scale_factor=1, color_scheme="light", locale="en-US",
                args=["--disable-background-networking", "--disable-component-update", "--disable-extensions",
                      "--disable-crash-reporter", "--disable-sync", "--no-first-run", "--disable-gpu",
                      f"--disk-cache-dir={temp / 'edge-cache'}", f"--crash-dumps-dir={temp / 'crashes'}"],
            )
            try:
                records = [verify_one(context, f) for f in files]
            finally:
                context.close()
    report = {"passed": all(r["passed"] for r in records), "n_figures": len(records), "figures": records}
    (QA / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    for row in records:
        failed = [k for k, ok in row["checks"].items() if not ok]
        print(f"{row['svg']}: {', '.join(failed) if failed else 'PASS'} "
              f"({row['text_labels']} labels, {row['markers']} data points)")
    print(QA / "verification.json")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
