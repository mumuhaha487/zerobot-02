"""Build purpose-separated input archives from explicit file lists."""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/"perception"
FILES = {
    "fit": ["runtime.py","train.py","train_lock.json","fit_input/train.jsonl",
            "fit_input/senses.json","fit_input/split.json"],
    "blind": ["blind.py","neutral.json","blind_input/sense_requests.jsonl","blind_input/action_requests.jsonl"],
}


def pack(name):
    (ROOT/"transfer").mkdir(exist_ok=True)
    archive = ROOT/"transfer"/(name+"-input.zip")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in FILES[name]:
            z.write(SOURCE/f, f)
    print(archive, archive.stat().st_size)


if __name__=="__main__":
    pack(sys.argv[1])
