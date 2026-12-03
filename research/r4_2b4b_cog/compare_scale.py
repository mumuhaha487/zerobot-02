"""Registered T2 contrast on two completed, matching locked panels."""
import argparse
import json
from pathlib import Path
from scoring import LOCK, get, groups, paired_ci, verify_lock


def t2_scale_delta(previous, new, arm="lm_no_body"):
    digest=verify_lock()
    locked=get(LOCK/"T2_test.json")
    def aligned(directory):
        data=get(Path(directory)/"T2_test_trials.json")
        rs=data["rows"]
        by_id={r["id"]:r for r in rs}
        if data["lock"]!=digest or data["split"]!="test" or len(by_id)!=len(rs) or set(by_id)!={r["id"] for r in locked}:
            raise ValueError("Unmatched trial IDs or study version")
        ordered=[by_id[r["id"]] for r in locked]
        for expected,actual in zip(locked,ordered):
            if any(actual[k]!=expected[k] for k in ("task","block","pair","label","text","body","utilities")):
                raise ValueError("Counterfactual panel changed")
        return [r["arms"][arm]["action"] for r in ordered]
    pa,pb=aligned(previous),aligned(new)
    units,delta=[],[]
    for ix in groups(locked,lambda r:r["pair"]).values():
        assert len(ix)==2
        units.append(locked[ix[0]])
        delta.append(int(all(pb[i]==locked[i]["label"] for i in ix))-
                     int(all(pa[i]==locked[i]["label"] for i in ix)))
    ci=paired_ci(units,delta)
    return dict(arm=arm,pairs=len(delta),paired_pair_exact_gain=ci,gate=ci["mean"]>=.1 and ci["lo"]>0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous")
    parser.add_argument("new")
    args=parser.parse_args()
    print(json.dumps(t2_scale_delta(args.previous,args.new),indent=2))
