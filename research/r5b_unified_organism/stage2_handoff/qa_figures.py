"""Render the delivered SVGs without GPU acceleration and check their visible pixel extent."""

import argparse
import os
import shutil
from pathlib import Path
import subprocess
import tempfile
from xml.etree import ElementTree as ET
from PIL import Image, ImageChops


def main(folder):
    edge = shutil.which("msedge") or shutil.which("microsoft-edge") or shutil.which("chromium")
    if not edge:
        edge = Path(os.environ.get("ProgramFiles(x86)", "")) / "Microsoft/Edge/Application/msedge.exe"
    with tempfile.TemporaryDirectory(dir=folder,ignore_cleanup_errors=True) as tmp:
        for source in sorted(folder.glob("*.svg")):
            root=ET.parse(source).getroot()
            w,h=int(root.attrib["width"]),int(root.attrib["height"])
            target=(Path(tmp)/(source.stem+".png")).resolve()
            opts=["--headless=new","--disable-gpu","--disable-extensions","--disable-background-networking",
                  "--no-first-run","--hide-scrollbars",
                  "--user-data-dir="+str((Path(tmp)/"profile").resolve()),"--force-device-scale-factor=1",
                  f"--window-size={w},{h}",f"--screenshot={target}",source.resolve().as_uri()]
            subprocess.run([edge,*opts],check=True,capture_output=True,timeout=40,
                           creationflags=subprocess.CREATE_NO_WINDOW)
            with Image.open(target) as img:
                rgb=img.convert("RGB")
                bounds=ImageChops.difference(rgb,Image.new("RGB",rgb.size,"white")).getbbox()
                if rgb.size!=(w,h) or not bounds or bounds[2]-bounds[0]<w*.65 or bounds[3]-bounds[1]<h*.78:
                    raise ValueError(f"{source.name}: size {rgb.size} bounds {bounds}")
                print(source.name, rgb.size, bounds)


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("directory",type=Path)
    main(p.parse_args().directory.resolve())
