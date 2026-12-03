"""Export signed training panels and blind inputs from the frozen R4/R6B files."""
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
LOCK = RESEARCH / "r4_2b4b_cog" / "benchmark_locked"
R6 = RESEARCH / "r6b_colab_diffbridge"
MODELS = {"Qwen/Qwen3-1.7B": "", "Qwen/Qwen3-4B": "4b"}
ARMS = ("m2_pair", "m2_matched_ce", "m2_legacy_ce", "fixed", "none", "text")
SEEDS = (101, 202, 303)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def blob(path):
    return json.loads(path.read_bytes())


def pack():
    files = {}
    manifest = blob(LOCK / "manifest.json")["files"]
    sources = {}
    for task, counts in (("T1", (128, 192)), ("T3", (256, 384))):
        seen = set()
        for split, export, n in zip(("train", "test"), ("train", "public"), counts):
            path = LOCK / f"{task}_{split}.json"
            assert sha(path.read_bytes()) == manifest[f"benchmark_locked/{path.name}"]
            rows = blob(path)
            worlds = {r["block"] for r in rows}
            assert len(rows) == n == len({r["id"] for r in rows}) and not seen & worlds
            seen |= worlds
            fields = ["id", "block", "text", "body"] + (["label"] if split == "train" else [])
            b = "".join(json.dumps({k: r[k] for k in fields}, separators=(",", ":"), ensure_ascii=False)
                        + "\n" for r in rows).encode()
            name = f"{task}_{export}.jsonl"
            assert b == (R6 / "data" / name).read_bytes()
            if split == "train":
                groups = Counter((r["block"], r["text"]) for r in rows)
                assert set(groups.values()) == {2}
            files[f"data/{name}"] = b
            sources[name] = dict(n=n, worlds=len(worlds), fields=fields, source_sha=sha(path.read_bytes()))
    for name in ("r2b_neutral.json", "r3b_neutral.json"):
        files["corpora/" + name] = (R6 / "corpora" / name).read_bytes()
    for name in ("bridge.py", "train.py", "audit_language.py"):
        files[name] = (R6 / "scripts" / name).read_bytes()
    locks = {}
    for model, subdir in MODELS.items():
        hist = R6 / "results" / subdir
        cfg = blob(hist / "protocol.json")
        for name, expected in cfg["script_sha256"].items():
            assert sha(files[name]) == expected
        locks[model] = dict(revision=cfg["revision"], legacy_epochs={
            t: blob(hist / "logs" / f"{t}_selection.json")["selected_epoch"] for t in ("T1", "T3")})
    files["run_bridge.py"] = (HERE / "run_bridge.py").read_bytes()
    files["input_lock.json"] = json.dumps(dict(model=locks, sources=sources,
        sha256={name: sha(b) for name, b in files.items()}), sort_keys=True, indent=2).encode()
    with ZipFile(HERE / "remote.zip", "w") as z:
        for name, b in sorted(files.items()):
            info = ZipInfo(name)
            info.compress_type = ZIP_DEFLATED
            z.writestr(info, b)
    (HERE / "input_lock.json").write_bytes(files["input_lock.json"])
    print("remote.zip", sha((HERE / "remote.zip").read_bytes()))


if __name__ == "__main__":
    pack()
