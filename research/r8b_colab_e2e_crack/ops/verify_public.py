"""Verify the published R8B records without a cloud session, weights or original ZIPs."""

from datetime import datetime
import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
REC = ROOT / "receipts"


def read(path):
    return json.loads(path.read_bytes())


def require(condition, label):
    if not condition:
        raise ValueError(label)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    archive = read(REC / "public_paths.json")
    for row in archive["files"]:
        path = (ROOT / row["path"]).resolve()
        require(ROOT in path.parents and digest(path) == row["published_sha256"], row["path"])

    offline = read(REC / "offline_verification.json")
    release = read(REC / "release.json")
    stop = read(REC / "stop_ok.json")
    require(stop["session"] == release["session"] == offline["session"], "session labels")
    require(release["absent"] and release["stop_rc"] == 0 and
            release["response"] in ("No active sessions found on server.", "Named session absent."), "release record")
    stop_time = datetime.fromisoformat(offline["stop_started"])
    require(stop_time <= datetime.fromisoformat(release["confirmed_utc"]), "release time")
    names = {"bridge17", "bridge4", "fit", "blind"}
    require(names == set(release["downloads"]) == set(offline["transfers"]), "transfer names")
    for job in sorted(names):
        proof = read(REC / (job + ".verified.json"))
        saved = offline["transfers"][job]
        require(proof == release["downloads"][job] and proof["success"] and
                datetime.fromisoformat(proof["verified_utc"]) <= stop_time, job)
        require((proof["bytes"], proof["count"], proof["sha256"]) ==
                (saved["bytes"], saved["files"], saved["sha256"]), job + " summary")

    total = 0
    for name in ("results17", "results4"):
        folder = ROOT / "bridge" / name
        lock = read(folder / "predictions_lock.json")
        require(lock["model_lock_sha256"] == digest(folder / "model_lock.json"), name + " model lock")
        for rel, expected in lock["sha256"].items():
            path = (folder / rel).resolve()
            require(folder in path.parents and digest(path) == expected, name + "/" + rel)
        n = sum(len(read(p)) for p in (folder / "predictions").glob("*.json"))
        require(n == 10368 == offline["bridge"][name]["n"], name + " blind rows")
        total += n
    links = re.findall(r"\[[^\]]*\]\(([^ )]+)\)", (ROOT / "REPORT_R8B_COLAB_CRACK.md").read_text(encoding="utf-8"))
    require(len(links) >= 12, "report links")
    for rel in links:
        target = (ROOT / rel).resolve()
        require(ROOT in target.parents and target.exists(), "report link: " + rel)
    print(f'{len(archive["files"])} published hashes; 4 download receipts; {total} blind predictions; {len(links)} report links')


if __name__ == "__main__":
    main()
