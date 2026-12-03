"""Rasterize final SVGs with installed Edge and inspect actual text bounds."""
from pathlib import Path
import tempfile
from playwright.sync_api import sync_playwright
from PIL import Image
from scoring import ROOT, put, sha


def main():
    d=ROOT/"results_stage2"
    out=d/"figure_qa"
    out.mkdir(exist_ok=True)
    result={}
    with sync_playwright() as api:
        browser=api.chromium.launch(channel="msedge",headless=True,args=["--disable-gpu","--disable-extensions"])
        page=browser.new_page(viewport={"width":1120,"height":760},device_scale_factor=1)
        for name in ("cognition_scaling","hardware_pareto"):
            src=d/(name+".svg")
            page.goto(src.as_uri())
            g=page.locator("svg")
            # SVG text geometry uses the actual installed CJK fallback fonts.
            info=g.evaluate("""e=>{
                const v=e.viewBox.baseVal;
                const ts=[...e.querySelectorAll('text')].filter(x=>x.textContent.trim()).map(el=>{
                    const a=el.getBBox();return [el.textContent,a.x,a.y,a.width,a.height];});
                let outside=ts.filter(([s,x,y,w,h])=>x<-.5||y<-.5||x+w>v.width+.5||y+h>v.height+.5);
                const overlaps=[];
                for(let i=0;i<ts.length;i++) for(let j=0;j<i;j++){
                    const [a,x,y,w,h]=ts[i],[b,X,Y,W,H]=ts[j];
                    if(Math.min(x+w,X+W)-Math.max(x,X)>2 && Math.min(y+h,Y+H)-Math.max(y,Y)>2)
                        overlaps.push([a,b]);
                }
                return {labels:ts.length,outside,overlaps,width:v.width,height:v.height};}""")
            target=out/(name+".png")
            g.screenshot(path=str(target))
            with Image.open(target) as img:
                info["quantized_colors"]=len(img.convert("RGB").quantize(colors=128).getcolors())
            info["svg_sha256"]=sha(src)
            info["raster_sha256"]=sha(target)
            result[name]=info
        browser.close()
    ok=all(m["labels"]>8 and not m["outside"] and not m["overlaps"] and m["quantized_colors"]>20 for m in result.values())
    put(out/"verification.json",dict(passed=ok,figures=result))
    if not ok:
        raise ValueError(result)
    print("Rendered and checked",list(result))


if __name__=="__main__":
    main()
