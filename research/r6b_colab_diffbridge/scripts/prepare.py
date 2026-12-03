"""Export allowlisted fields, verify the R4 lock, and keep test answers local."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT.parent / "r4_2b4b_cog" / "benchmark_locked"
TASKS = ("T1", "T3")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_locked(task, split):
    file = LOCK / f"{task}_{split}.json"
    manifest = json.loads((LOCK / "manifest.json").read_bytes())["files"]
    if digest(file) != manifest[f"benchmark_locked/{file.name}"]:
        raise ValueError(f"Lock mismatch: {file.name}")
    return json.loads(file.read_bytes())


def export():
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    manifest = {}
    for task in TASKS:
        blocks = set()
        for split, dest in (("train", "train"), ("test", "public")):
            rows = read_locked(task, split)
            expected = {"T1": (128, 192), "T3": (256, 384)}[task][int(split == "test")]
            worlds = {r["block"] for r in rows}
            assert len(rows) == expected and len({r["id"] for r in rows}) == expected
            assert not worlds & blocks
            blocks |= worlds
            fields = ["id", "block", "text", "body"] + (["label"] if split == "train" else [])
            out = data / f"{task}_{dest}.jsonl"
            with out.open("w", encoding="utf-8", newline="\n") as f:
                for row in rows:
                    public = {k: row[k] for k in fields}
                    print(json.dumps(public, ensure_ascii=False, separators=(",", ":")), file=f)
            manifest[out.name] = dict(rows=expected, worlds=len(worlds), fields=fields,
                                      sha256=digest(out), source_sha256=digest(LOCK / f"{task}_{split}.json"))
    (data / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    export()
