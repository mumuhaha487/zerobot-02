"""Verify all conventional 4B scores from historical logits and mirror the blind table."""
import hashlib
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "inputs/4b/conventional/readings.jsonl"
HISTORY = (HERE.parents[2] / "r5b_unified_organism/stage2_diagnostic/results/gpu/20261203T083849124335Z"
           / "4b/readings.jsonl")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run():
    anchor_bytes = (HERE / "anchors_4b.json").read_bytes()
    info = json.loads(anchor_bytes)
    raw, derived = HISTORY.read_bytes(), SOURCE.read_bytes()
    if sha(raw) != info["historical_readings_sha256"]:
        raise ValueError("R5B 4B readings changed")
    anchors = [info["anchors"][s] for s in ("N/A","...","[omitted]")]
    bias = [statistics.mean(xs) for xs in zip(*anchors, strict=True)]
    source = {r["text_sha256"]:r["five_logits"] for r in map(json.loads,raw.splitlines())}
    rows = 0
    for line in derived.splitlines():
        r = json.loads(line)
        z = source.pop(r["text_sha256"])
        scores = [x-y for x,y in zip(z,bias,strict=True)]
        if r["five_logits"] != scores or r["predicted"] != max(range(5),key=scores.__getitem__):
            raise ValueError("4B five-class conventional baseline mismatch")
        rows += 1
    if source or rows != 1776:
        raise ValueError("incomplete 4B baseline mirror")
    out = HERE / "ref_cal"
    out.mkdir(exist_ok=True)
    (out / "readings.jsonl").write_bytes(derived)
    report = {"model":"Qwen/Qwen3-4B", "config":"conventional", "n":rows,
              "rule":"all five scores = original logits minus three CPU-anchor means",
              "source":"../../inputs/4b/conventional/readings.jsonl", "labels_used":0,
              "bias":bias, "anchors_sha256":sha(anchor_bytes), "raw_readings_sha256":sha(raw),
              "readings_sha256":sha(derived), "every_score_and_prediction_exact":True}
    (out / "verification.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print("Verified",rows,"rows;",report["readings_sha256"])


if __name__ == "__main__":
    run()
