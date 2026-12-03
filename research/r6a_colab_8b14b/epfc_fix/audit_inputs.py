"""Verify the original Round 6A publication and selected locked R5B sources, read-only."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R6 = HERE.parent
R5 = R6.parent / "r5b_unified_organism"

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def inputs():
    manifest = R6 / "MANIFEST_R6A.json"
    published = json.loads(manifest.read_bytes())["published_files"]
    files = {"r6a_colab_8b14b/MANIFEST_R6A.json": sha(manifest)}
    for rel, meta in published.items():
        key = "r6a_colab_8b14b/" + rel
        p = R6/rel
        files[key] = sha(p)
        assert meta["sha256"] == files[key] and p.stat().st_size == meta["bytes"], rel
    locked = {R5/"organism.py", R5/"experiment.py"}
    for path in (R5/"world_locked", R5/"supplement"):
        locked.update(p for p in path.rglob("*") if p.is_file() and p.suffix in {".json",".jsonl",".py"})
    diag = R5/"stage2_diagnostic/results/gpu/20261203T083849124335Z"
    locked.update({diag/"capture.json", diag/"4b/readings.jsonl"})
    for p in sorted(locked):
        files[p.relative_to(R6.parent).as_posix()] = sha(p)
    return {"r6a_published_files":len(published), "files":files}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("stage", choices=["before","after"])
    stage = ap.parse_args().stage
    snap = inputs()
    first = HERE/"source_hashes.before.json"
    if stage == "after" or first.exists():
        assert snap == json.loads(first.read_bytes()), "source bytes changed since baseline"
    path = HERE/f"source_hashes.{stage}.json"
    path.write_text(json.dumps(snap,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(stage, len(snap["files"]), "source fingerprints;",snap["r6a_published_files"],"R6A published files match")

if __name__=="__main__":
    main()
