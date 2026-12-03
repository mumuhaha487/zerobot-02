"""Rebuild both scales' score sheets, figures and joined trial JSON after release."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(name, *args):
    subprocess.run([sys.executable, "-B", str(ROOT/"scripts"/(name+".py")), *map(str,args)], cwd=ROOT, check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify-figures", action="store_true", help="Check real rendered SVGs using Edge")
    args = ap.parse_args()
    for suffix in ("", "4b"):
        directory = ROOT/"results"/suffix
        run("score","--results",directory)
        run("swap_diagnostic","--results",directory)
        run("figures","--results",directory,"--out",ROOT/"figures"/suffix)
        run("report_tables","--results",directory)
    run("publish")
    if args.verify_figures:
        run("verify_figures","--expect","8")
