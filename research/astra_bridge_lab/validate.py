"""Audit data integrity and provenance; a failed scientific hypothesis is a valid result."""

import gzip
import hashlib
import json
import math
from pathlib import Path
from xml.etree import ElementTree


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def read(name):
    return json.loads((OUT / (name + ".json")).read_text(encoding="utf8"))


def run():
    b1,b2,t,d,blocks,prior,reward = map(read,("b1","b2","b2_timing","d3","d3_blocks","prior","reward_ablation"))
    assert b1["revision"] == b2["revision"] == d["model_commit"] == prior["revision"] == reward["model_revision"]
    assert b1["trainable_lm_parameters"] == 0 and b1["fingerprint_before_probe"] == b1["fingerprint_after_probe"]
    assert b1["equivalence"]["pass"] and b1["num_threads"] == prior["threads"] == t["threads"] == reward["threads"] == 4
    assert len(b1["latency"]["ttft_raw_ms"]) == len(b1["latency"]["tpot_raw_ms"]) == b1["latency"]["timed_pairs"]
    assert hashlib.sha256((OUT/"b2_prefix.pt").read_bytes()).hexdigest() == d["prefix_file_sha256"]
    assert len(b2["test_seeds"]) == len(set(b2["test_seeds"])) >= 16
    assert not set(b2["test_seeds"]) & {b2["train_seed"], *b2["dev_seeds"]}
    assert len(b2["arm_names"]) == 6
    with gzip.open(OUT/"b2_trials.jsonl.gz","rt",encoding="ascii") as f:
        raw=[json.loads(x) for x in f]
    transmissions=0
    for recorded, scored in zip(raw,b2["test"],strict=True):
        assert recorded["seed"] == scored["seed"]
        truth=[v[j] for v,j in zip(recorded["bits"],recorded["query"],strict=True)]
        for arm in b2["arm_names"]:
            energy=recorded["arm"][arm]["energy_after"]
            a=recorded["arm"][arm]["action_probe"]
            hv=sum(v>=2 for ep in energy for v in ep)/len(truth)
            assert math.isclose(hv,scored["arm"][arm]["HVS"],abs_tol=1e-12)
            assert math.isclose(sum(i==j for i,j in zip(a,truth,strict=True))/len(a),
                                scored["arm"][arm]["accuracy"],abs_tol=1e-12)
            transmissions+=len(a)
    assert read("b2_verify")["checks"]["verified_energy_updates"]==transmissions
    cats=["inner","speak","act","active_silence","not_ignited","resource_mask","timeout"]
    for block in blocks:
        for regime in ("natural","forced_fire"):
            for rec in block[regime].values():
                assert sum(rec[k] for k in cats)==rec["n"]==sum(rec["stop_reasons"].values())
        rc=block["fault_injection"]
        assert sum(rc[k] for k in cats)==rc["n"]
    assert all(v["agrees_with_cache"] for v in d["live_replays"])
    for lang, cases in prior["summary"].items():
        for name, vals in cases.items():
            rows=[r for r in prior["rows"] if r["lang"]==lang and r["case"]==name]
            n=sum(r["tokens"] for r in rows)
            assert n==vals["tokens"]
            assert abs(sum(r["kl"] for r in rows)/n-vals["kl_nats"])<1e-8
            assert abs(math.exp(sum(r["nll"]-r["base_nll"] for r in rows)/n)-vals["ratio"])<1e-8
            if name=="masked_00":
                assert abs(vals["kl_nats"]) < 1e-5 and abs(vals["ratio"]-1)<1e-5
    assert not reward["loads_supervised_B2_checkpoint"] and reward["LM_and_M1_frozen"]
    assert set(reward["heldout_world_seeds"]).isdisjoint(b2["test_seeds"])
    for file in ("bridge_summary.svg","prior_drift.svg","d3.svg"):
        assert ElementTree.parse(OUT/file).getroot().tag.endswith("svg")
    result = {"revision":b1["revision"], "trace_actions_verified":transmissions,
              "free_route_blocks":len(blocks),"prior_documents":len(read("prior")["rows"])//5,
              "reward_blocks":len(reward["heldout_world_seeds"]), "integrity":"passed"}
    (OUT/"validation.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result)


if __name__ == "__main__":
    run()
