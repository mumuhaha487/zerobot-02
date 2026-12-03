"""Build an allowlisted upload or verify the downloaded archive before releasing GPU."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "transfer"


def pack():
    RUN.mkdir(exist_ok=True)
    path = RUN / "inputs.zip"
    files = [ROOT / "scripts" / (n + ".py") for n in ["train","bridge","audit_language","remote_job"]]
    files += [ROOT/"data"/f"{t}_{s}.jsonl" for t in ("T1","T3") for s in ("train","public")]
    files += [ROOT/"corpora"/f"{t}_neutral.json" for t in ("r2b","r3b")]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for file in files:
            z.write(file, file.relative_to(ROOT).as_posix())
    return path


def unpack(scale):
    out = ROOT / "results" if scale == "1.7b" else ROOT / "results" / "4b"
    with zipfile.ZipFile(RUN/("results.zip" if scale == "1.7b" else "4b-results.zip")) as z:
        m = json.loads(z.read("transfer.json"))
        names = [i.filename for i in z.infolist()]
        assert len(names) == len(set(names)) and set(names) == {"transfer.json", *m["sha256"]}
        for name, h in m["sha256"].items():
            assert (out/name).resolve().is_relative_to(out.resolve())
            assert h == hashlib.sha256(z.read(name)).hexdigest(), name
        if m["success"]:
            for task in ("T1","T3"):
                for arm in ("m1","m2","fixed","none","text"):
                    for seed in (101,202,303):
                        tag = f"{task}_{arm}_{seed}"
                        for folder, ext in (("weights","pt"),("logs","json"),("timing","json"),("predictions","jsonl")):
                            assert f"{folder}/{tag}.{ext}" in names
            assert "language_audit.json" in names and "model_lock.json" in names
            for key, h in json.loads(z.read("model_lock.json"))["sha256"].items():
                assert m["sha256"][key] == h
        z.extractall(out)
        for name, h in m["sha256"].items():
            assert h == hashlib.sha256((out/name).read_bytes()).hexdigest(), name
    print("verified", len(names), "files; success =", m["success"])
    return m["success"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pack", "unpack"])
    ap.add_argument("--scale", choices=["1.7b","4b"], default="1.7b")
    args = ap.parse_args()
    if args.mode == "pack":
        print(pack())
    else:
        raise SystemExit(0 if unpack(args.scale) else 2)
