"""Render the comparison SVG and check plotted pixels and label bounds with Edge."""
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from xml.etree.ElementTree import parse

from PIL import Image
from playwright.sync_api import sync_playwright
from pack_bridge import HERE, R6, sha
sys.dont_write_bytecode = True
sys.path.insert(0, str(R6/"scripts"))
from verify_figures import DOM, inspect_labels, inspect_markers, private_environment


def check():
    path=HERE/"bridge_comparison.svg"
    el=parse(path).getroot()
    width,height=int(el.attrib["width"]),int(el.attrib["height"])
    edge=Path(os.environ.get("ProgramFiles(x86)",""))/"Microsoft/Edge/Application/msedge.exe"
    with tempfile.TemporaryDirectory(prefix=".chart-",dir=HERE) as tmp:
        base=Path(tmp)
        with private_environment(base), sync_playwright() as pw:
            context=pw.chromium.launch_persistent_context(user_data_dir=str(base/"profile"),
                executable_path=str(edge),headless=True,viewport={"width":width,"height":height},
                device_scale_factor=1,args=["--disable-background-networking","--disable-sync","--disable-extensions",
                                            "--no-first-run","--disable-gpu","--disable-crash-reporter"])
            try:
                page=context.pages[0]
                page.goto(path.as_uri())
                dom=page.evaluate(DOM)
                png=page.screenshot()
            finally:
                context.close()
    outside,overlap=inspect_labels(dom["labels"],width,height)
    failures=inspect_markers(Image.open(io.BytesIO(png)).convert("RGB"),dom["circles"])
    result=dict(svg_sha256=sha(path.read_bytes()),png_sha256=sha(png),viewport=[width,height],
        labels=len(dom["labels"]),markers=len(dom["circles"]),out_of_bounds=outside,overlap=overlap,
        missing_markers=failures,passed=not(outside or overlap or failures) and len(dom["circles"]) in (18,36))
    (HERE/"bridge_comparison.png").write_bytes(png)
    (HERE/"figure_check.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False))
    return result["passed"]


if __name__=="__main__":
    raise SystemExit(0 if check() else 1)
