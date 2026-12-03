"""Regression of the Round 8B adapter against archived, real-model readings."""

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import replay as rep

r = rep.r


def verify():
    rep.limit_cpu()
    rep.original_locks()
    archive = r.CAPTURE/"4b/readings.jsonl"
    slim = [x for x in r.lines(archive) if x["split"] == "holdout" or x["kind"] != "appraisal"]
    rows = rep.parse_readings(slim)
    checks = {}
    for name,invalid in {
        "missing":slim[1:], "duplicate":slim+[slim[0]],
        "nan_logit":[{**slim[0],"five_logits":[float("nan")]*5},*slim[1:]],
        "changed_text":[{**slim[0],"text":"mismatch"},*slim[1:]],
        "wrong_class":[{**slim[0],"predicted":(slim[0]["predicted"]+1)%5},*slim[1:]],
    }.items():
        try:
            rep.parse_readings(invalid)
        except ValueError:
            checks[name] = "rejected"
        else:
            raise ValueError(f"bad sensory input accepted: {name}")
    results = {}
    for mode in ("dual","model_free"):
        bridge = r.sense_bridge(rows)
        main = r.e.run_arm(mode,bridge)
        old = r.load(r.PRIMARY/"4b"/mode/"arm_result.json")
        r.require(r.canonical(main) == r.canonical({k:old[k] for k in main}), "4B mismatch: "+mode)
        results["4b_native/"+mode] = {"primary_exact_blocks":24}
        if mode == "dual":
            short = r.probe.measure(mode,bridge,main)
            r.require(r.canonical(short) == r.canonical(r.load(r.GPU_SUP)["arms"]["4b"]),
                      "4B supplement mismatch")
            results["4b_native/"+mode]["supplement_exact_blocks"] = 24
    path = rep.R6/"perception/8b/actions.jsonl"
    digest = rep.published(path)
    old_path = rep.R6/"body/8b/stateless_p0/primary.json"
    rep.published(old_path)
    main = r.e.run_arm("stateless",rep.actions(path))
    r.require(r.canonical(main) == r.canonical(r.load(old_path)), "8B action replay mismatch")
    results["8b_native/stateless"] = {"primary_exact_blocks":24, "n_action_readings":1740}
    report = {"primary_and_supplement":results,"negative_inputs":checks,
              "historical_4b_readings_sha256":r.sha(archive), "historical_8b_actions_sha256":digest,
              "n_readings_after_filter":len(rows), "r5b_locks":rep.original_locks()}
    r.save(rep.RESULTS/"replay_self_test.json",report)
    print(json.dumps(results))


if __name__ == "__main__":
    verify()
