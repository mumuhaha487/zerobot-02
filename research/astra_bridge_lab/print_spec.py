"""Render the three-page contract; verify pagination, text and page images.

Requires markdown-it-py, Playwright, pypdf, Pillow, local Chromium and Poppler.
Set CHROME_BIN and PDFTOPPM when the executables aren't in standard locations.
"""

import hashlib
import html
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from markdown_it import MarkdownIt
from PIL import Image
from playwright.sync_api import sync_playwright
from pypdf import PdfReader


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
QA = RESULTS / "spec_qa"
CSS = """
@page { size: A4; margin: 0; }
* { box-sizing: border-box; }
body { margin: 0; color: #1c282e; font: 11.2pt/1.56 "Microsoft YaHei", "Noto Sans CJK SC", sans-serif; }
.sheet { width: 210mm; height: 296mm; padding: 12mm 15mm 14mm;
         position: relative; break-after: page; }
.sheet:last-of-type { break-after: auto; }
.sheet:not(:first-of-type) { font-size: 12pt; line-height: 1.66; }
.sheet:not(:first-of-type) p { margin: 3.2mm 0; }
.sheet:nth-of-type(2) table { font-size: 10.2pt; line-height: 1.5; }
header, footer { display: flex; justify-content: space-between; align-items: baseline;
                 font-size: 9pt; color: #47585e; }
header { border-bottom: 1px solid #52767c; padding-bottom: 2mm; margin-bottom: 4mm; }
header b { color: #176451; }
footer { position: absolute; bottom: 9mm; left: 15mm; right: 15mm;
         border-top: 1px solid #b5c4c5; padding-top: 2mm; }
h1, h2 { margin: 0; line-height: 1.2; color: #152f37; }
h1 { font-size: 27pt; margin: 1mm 0 3.5mm; }
h2 { font-size: 21pt; margin: 0 0 4mm; }
.sheet:first-of-type h2 { font-size: 16pt; margin: 4mm 0 2mm; }
p { margin: 2.5mm 0; text-align: justify; }
strong { color: #095746; font-weight: 700; }
table { font-size: 9.45pt; line-height: 1.43; border-collapse: collapse;
        width: 100%; table-layout: fixed; margin: 3mm 0; }
th, td { border-bottom: 1px solid #ccdad8; padding: 1.4mm 1.8mm;
         text-align: left; vertical-align: top; overflow-wrap: anywhere; }
th { background: #dfede8; color: #174a3e; font-weight: 700; border-top: 2px solid #35705c; }
tbody tr:nth-child(even) { background-color: #f2f6f4; }
.sheet:nth-of-type(1) th:nth-child(1) { width: 17%; }
.sheet:nth-of-type(1) th:nth-child(2) { width: 25%; }
.sheet:nth-of-type(1) th:nth-child(3) { width: 21%; }
.sheet:nth-of-type(2) th:nth-child(1) { width: 12%; }
.sheet:nth-of-type(2) th:nth-child(2) { width: 50%; }
"""


def binary(items):
    for item in items:
        if not item:
            continue
        p = Path(item)
        if p.is_file():
            return str(p.resolve())
    return None


def build():
    source = ROOT / "MINIMAL_SPEC.md"
    sections = source.read_text(encoding="utf-8").split("<!-- page -->")
    assert len(sections) == 3
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    flow = []
    for i, section in enumerate(sections, 1):
        flow.append(f'<section class="sheet"><header><b>架构契约</b><span>ASTRA　/　R2B</span></header>'
                    f'<article>{md.render(section)}</article>'
                    f'<footer><span>{html.escape("零文本身体桥 · 工程验收")}</span>'
                    f'<span>{i:02} / 03</span></footer></section>')
    doc = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>极简数字生命核心契约</title>'
           f'<style>{CSS}</style><body>{"".join(flow)}</body></html>')
    chrome = binary([os.environ.get("CHROME_BIN"), shutil.which("chromium"),
                     shutil.which("google-chrome"),
                     Path(os.environ.get("ProgramFiles", ".")) / "Google/Chrome/Application/chrome.exe",
                     Path(os.environ.get("ProgramFiles(x86)", ".")) / "Microsoft/Edge/Application/msedge.exe"])
    poppler = binary([os.environ.get("PDFTOPPM"), shutil.which("pdftoppm"),
                      Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/native/"
                                    "poppler/Library/bin/pdftoppm.exe"])
    if not poppler:
        raise FileNotFoundError("Set PDFTOPPM to the Poppler pdftoppm executable")
    QA.mkdir(parents=True, exist_ok=True)
    pdf = RESULTS / "MINIMAL_SPEC.pdf"
    with tempfile.TemporaryDirectory(dir=QA, prefix="print-") as tmp:
        os.environ.update(TEMP=tmp, TMP=tmp, TMPDIR=tmp)
        with sync_playwright() as p:
            browser = p.chromium.launch_persistent_context(
                user_data_dir=str(Path(tmp) / "profile"), executable_path=chrome, headless=True,
                args=["--disable-gpu", "--disable-crash-reporter", "--disable-breakpad"],
            )
            page = browser.pages[0]
            page.set_content(doc, wait_until="load")
            page.emulate_media(media="print")
            page.evaluate("document.fonts.ready")
            geometry = page.locator(".sheet").evaluate_all("""s => s.map(p => {
              const f = p.querySelector('footer').getBoundingClientRect();
              const a = p.querySelector('article').getBoundingClientRect();
              return {footer_clearance_px:f.top-a.bottom, width_px:a.width};
            })""")
            assert min(g["footer_clearance_px"] for g in geometry) >= 9, geometry
            page.pdf(path=str(pdf), prefer_css_page_size=True, print_background=True)
            browser.close()
        reader = PdfReader(pdf)
        assert len(reader.pages) == 3
        run = subprocess.run([poppler, "-r", "110", "-png", str(pdf), str(QA / "page")],
                             check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert run.returncode == 0
        text_witness = ["身体快照", "5404", "149.59"]
        checks, thumbs = [], []
        for i, (page, witness) in enumerate(zip(reader.pages, text_witness), 1):
            compact = re.sub(r"\s+", "", page.extract_text())
            assert witness in compact and f"{i:02}/03" in compact, (i, witness)
            with Image.open(QA / f"page-{i}.png") as picture:
                pix = picture.convert("L")
                ink = sum(pix.histogram()[:165]) / (pix.width * pix.height)
                assert .03 < ink < .4, (i, ink)
                thumb = picture.convert("RGB")
                thumb.thumbnail((410, 580))
                thumbs.append(thumb)
                checks.append({"page": i, **geometry[i-1], "text_witness": witness,
                               "render_px": list(picture.size), "ink_fraction": ink})
        overview = Image.new("RGB", (3 * 424, 596), "#dfe6e2")
        for i, pic in enumerate(thumbs):
            overview.paste(pic, (7 + i * 424, 8))
        overview.save(QA / "overview.png")
        han = len(re.findall(r"[\u3400-\u9fff]", "".join(sections)))
        assert 2000 <= han <= 3500, han
        (QA / "checks.json").write_text(json.dumps({
            "pages": 3, "han_characters": han,
            "md_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(), "checks": checks,
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{pdf} | 3 A4 pages | {han} Han characters")


if __name__ == "__main__":
    build()
