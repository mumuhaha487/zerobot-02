"""Check public redactions and the R4C, R6A and R8A evidence manifests offline."""

from hashlib import file_digest
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
R4 = ROOT / "research/r4c_emergent_agency"
R6 = ROOT / "research/r6a_colab_8b14b"
R8A = ROOT / "research/r8a_higher_emergence"


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def member(base, relative):
    path = (base / relative).resolve()
    if not path.is_relative_to(base) or not path.is_relative_to(ROOT / "research"):
        raise ValueError(f"Invalid archive path: {relative}")
    return path


def check(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path.relative_to(ROOT)}")


def main():
    records = load(ROOT / "PUBLIC_ARCHIVE.json")["files"]
    public = {member(ROOT, item["path"]): item for item in records}
    if len(public) != len(records):
        raise ValueError("Duplicate public archive path")
    for path, item in public.items():
        check(path, item["published_sha256"])

    manifest = R4 / "MANIFEST.json"
    check(manifest, load(R4 / "REPRODUCED.json")["manifest_sha256"])
    r4 = load(manifest)
    for group in ("source", "artifacts"):
        for name, expected in r4[group].items():
            check(member(R4, name), expected)
    print(f"Public archive: {len(public)} files. R4C: {len(r4['source']) + len(r4['artifacts'])} original files.")

    manifest = R6 / "MANIFEST_R6A.json"
    check(manifest, "1eb0053c15cb1f61d9773a2e65b0996f551a4d907e4c6895080bc9886c520a28")
    files = load(manifest)["published_files"]
    changed = 0
    for name, item in files.items():
        path = member(R6, name)
        if path in public:
            if public[path]["original_sha256"] != item["sha256"]:
                raise ValueError(f"Original digest not accounted for: {name}")
            changed += 1
        else:
            check(path, item["sha256"])
    print(f"R6A: {len(files) - changed} original files and {changed} documented public copies.")

    replay = load(R8A / "REPRODUCED.json")
    for name, expected in replay["source_sha256"].items():
        check(member(R8A, name), expected)
    for name, runs in replay["artifacts"].items():
        path = member(R8A, name)
        if runs["run_1"] != runs["run_2"] or path.stat().st_size != runs["bytes"]:
            raise ValueError(f"R8A replay mismatch: {name}")
        check(path, runs["run_1"])
    print(f"R8A: {len(replay['source_sha256'])} source files and {len(replay['artifacts'])} repeat-run artifacts.")


if __name__ == "__main__":
    main()
