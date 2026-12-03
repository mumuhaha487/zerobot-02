"""Content-addressed, create-once experiment lock, independent of execution outcomes."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "world_locked/manifest.json"
FILES = ("protocol.json", "experiment.py", "organism.py", "cpu_guard.py", "lock_protocol.py",
         "run_stage1.py", "run_stage2_gpu.py", "world_locked/corpus.py",
         "world_locked/audit.py", "world_locked/audit.json", "world_locked/observations.jsonl",
         "world_locked/README.md",
         "test_organism.py", "test_stage2.py", "test_experiment.py")
SHARED = ("r4_shared/gguf_gpu_bridge.py", "r4_shared/manifest.json")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def material():
    audit = json.loads((ROOT/"world_locked/audit.json").read_bytes())
    historic = {p: sha(ROOT.parent/p) for p in audit["historical_sources"]}
    if historic != audit["historical_sources"]:
        raise ValueError("R3B/R4B corpus changed relative to the overlap audit")
    return {"schema": 1, "scope": "Stage 1 protocol and Stage 2 entry before held-out scoring",
            "files_sha256": {p: sha(ROOT/p) for p in FILES},
            "referenced_sha256": {p: sha(ROOT.parent/p) for p in SHARED},
            "historical_sources_sha256": historic, "language": "en", "heldout_blocks": 24,
            "rng": "SHA-256(protocol seed, block, stream), then Python random.Random",
            "stage1_arms": ["oracle_dual", "bow_dual", "static", "oracle_mf"],
            "decision": "Report all blocks and all preregistered gates, regardless of outcome"}


def verify_lock():
    locked = json.loads(MANIFEST.read_bytes())
    content = material()
    expected = {k:v for k,v in locked.items() if k != "locked_utc"}
    if expected != content:
        raise ValueError("Locked corpus, protocol, backend source or runner hash mismatch")
    return {"manifest_sha256": sha(MANIFEST), "locked_utc": locked["locked_utc"],
            "verified_local_files": len(FILES), "heldout_blocks": locked["heldout_blocks"]}


def create():
    content = material()
    content["locked_utc"] = datetime.now(timezone.utc).isoformat()
    with MANIFEST.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(content, out, sort_keys=True, indent=2)
        out.write("\n")
    return verify_lock()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--create", action="store_true")
    print(json.dumps(create() if parser.parse_args().create else verify_lock(), indent=2))
