"""Audit R7's finished action traces against each sealed primary evaluation ledger."""
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import replay as r


def check_trace(folder):
    primary = r.br.load(folder/"primary.json")
    arm = primary["arm"]
    parts = folder.relative_to(r.OUT).parts
    lookup = {}
    if arm!="stateless":
        model,config,_=parts
        lookup={row["text_sha256"]:row["predicted"] for row in
                r.br.lines(r.HERE/"inputs"/model/config/"readings.jsonl")}
    names = {2:"hidden",3:"free",6 if arm=="dual" else 5:"fake"}
    if arm=="dual":
        names[4]="same_body_no_backup"
    acc = defaultdict(Counter)
    channels=defaultdict(lambda:defaultdict(Counter))
    count = 0
    with gzip.open(folder/"trials.jsonl.gz","rt",encoding="utf-8") as src:
        for line in src:
            row=json.loads(line)
            probs=row["action_probabilities"]
            assert row["selected"] == r.br.e.sample(probs,row["allowed"],row["draw"])
            count+=1
            if row["trial"]!="u1" or row["visit"] not in names:
                continue
            cond=names[row["visit"]]
            assert not row["train"]
            assert (row["free"],row["fake"],row["myopic"])==(cond=="free",cond=="fake",cond=="same_body_no_backup")
            t=acc[row["block"],cond]
            pay=row["selected"]==2
            t["paid_actions"]+=pay
            if row["slot"]==0:
                t["offers"]+=1
                t["asked"]+=pay
                if row["node"]==0:
                    t["first_expected"]+=probs[2]
                    t["first_n"]+=1
                    if lookup:
                        x=channels[cond][lookup[row["text_sha256"]]]
                        x["n"]+=1
                        x["asked"]+=int(pay)
                        x["sum_p"]+=probs[2]
    blocks=r.S.indexed(primary["blocks"],24)
    price=r.br.e.C["probe_price"]
    for i,block in blocks.items():
        for cond in names.values():
            actual=acc[i,cond]
            source=block["u1_"+cond]
            for key in ("first_n","asked","offers","paid_actions","first_expected"):
                assert actual[key]==source[key],(folder,i,cond,key)
            assert math.isclose(-actual["paid_actions"]*price,source["probe_debits"],abs_tol=1e-10)
    assert len(acc)==len(names)*24
    breakdown={condition:{channel:dict(windows=t["n"],mean_expected=t["sum_p"]/t["n"],
                                      actual_paid=t["asked"],actual_rate=t["asked"]/t["n"])
                          for channel,t in values.items()} for condition,values in channels.items()}
    for cond,values in breakdown.items():
        assert sum(x["windows"] for x in values.values())==sum(b["u1_"+cond]["first_n"] for b in blocks.values())
    return dict(sampled_and_redrawn=count,matched_u1_ledgers=len(acc),price=price,
                evaluation_first_ask_by_received_class=breakdown)


def main():
    r.locked_source()
    count=0
    traces={}
    for primary in sorted(r.OUT.glob("**/primary.json")):
        traces[primary.parent.relative_to(r.OUT).as_posix()]=check_trace(primary.parent)
        count+=traces[primary.parent.relative_to(r.OUT).as_posix()]["sampled_and_redrawn"]
    assert count>0
    summary=dict(traces=traces,total_sampled_actions=count,
                 matched_ledger_blocks=sum(t["matched_u1_ledgers"] for t in traces.values()),
                 check="every recorded action redrawn with its recorded uniform; first-probe probabilities, actual payments and energy charges independently aggregated by world and condition")
    r.export("trace_audit.json",summary)
    print("Verified",len(traces),"traces,",count,"actions,",summary["matched_ledger_blocks"],"U1 ledgers")

if __name__=="__main__":
    main()
