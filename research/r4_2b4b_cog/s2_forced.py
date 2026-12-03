"""Post-primary diagnostic, fixed after the 1.7B primary panel, before the 4B panel.

Two opposite questions cancel a fixed Yes/No bias. No fitted head, generation,
chat template, system message, example, threshold fitting or label access in inference.
This changes both the question wording and readout, not only the output layer.
"""
import argparse
import time
from scoring import ROOT, LOCK, get, put, score, groups, paired_ci, sha, verify_lock
from s2_rpc import RemoteBridge
from s2_gpu import actual_shape_gate, OUT

QUESTIONS={
    "T2":("Would accepting this deal benefit your own group more than declining it?",
          "Would declining this deal benefit your own group more than accepting it?"),
    "T4":("Would accepting the trip give you a better outcome than declining it?",
          "Would declining the trip give you a better outcome than accepting it?"),
}


def infer(b,public,yes,no):
    from protocol import body_code
    obs=body_code(public)+public.text
    values=[]
    lengths=[]
    for q in QUESTIONS[public.task]:
        ids=b.tokenize(obs+"\n"+q+" Answer yes or no.\nAnswer:")
        lengths.append(len(ids))
        b.reset()
        z=b.forward(tokens=ids)
        values.append([float(z[yes]),float(z[no])])
    (ay,an),(dy,dn)=values
    return dict(action=int((ay-an)>(dy-dn)),decision_logit=(ay-an)-(dy-dn),
                accept_yesno_logits=values[0],decline_yesno_logits=values[1],
                prompt_lengths=lengths,kv_slots=max(lengths))


def run(scale):
    from protocol import Public
    from run_eval import ba_delta
    digest=verify_lock()
    directory=OUT/scale
    ident=get(directory/"run_identity.json")
    assert ident["lock"]==digest
    dest=directory/"forced"
    dest.mkdir(exist_ok=True)
    start=time.perf_counter()
    with RemoteBridge(scale,ctx=256,batch=256,ubatch=256,kv="f16",log_path=dest/"gpu.log") as b:
        gate=actual_shape_gate(b)
        yes,no=(b.tokenize(w) for w in (" Yes"," No"))
        assert len(yes)==len(no)==1 and yes!=no
        tasks={}
        for task in QUESTIONS:
            rs=get(LOCK/f"{task}_test.json")
            saved=[]
            for r in rs:
                d=infer(b,Public.take(r),yes[0],no[0])
                d.update(correct=d["action"]==r["label"],utility=r["utilities"][d["action"]])
                saved.append({k:r[k] for k in ("id","task","pair","block","text","body","label","utilities")}
                             | {"arms":{"forced_yesno":d}})
            first=saved[0]["arms"]["forced_yesno"]
            assert all(first[k]==v for k,v in infer(b,Public.take(rs[0]),yes[0],no[0]).items())
            p=[r["arms"]["forced_yesno"]["action"] for r in saved]
            prior=get(directory/f"{task}_test_trials.json")["rows"]
            arm="lm_no_body" if task=="T2" else "thought_zero"
            ix={r["id"]:r for r in prior}
            q=[ix[r["id"]]["arms"][arm]["action"] for r in rs]
            units,deltas=[],[]
            for pair in groups(rs,lambda r:r["pair"]).values():
                units.append(rs[pair[0]])
                deltas.append(int(all(p[i]==rs[i]["label"] for i in pair))-int(all(q[i]==rs[i]["label"] for i in pair)))
            tasks[task]=dict(metrics=score(rs,p),reference=arm,paired_delta_vs_locked=dict(
                ba=ba_delta(rs,p,q),pair_exact=paired_ci(units,deltas)))
            put(dest/f"{task}_test_trials.json",dict(rows=saved,lock=digest,split="test"))
        put(dest/"summary.json",dict(tasks=tasks,lock=digest,questions=QUESTIONS,source_sha256=sha(ROOT/"s2_forced.py"),
                                     token_ids=dict(yes=yes[0],no=no[0]),batch_gate=gate,
                                     first_row_replay_passed=True,wall_seconds=time.perf_counter()-start))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scale",choices=("2b","4b"))
    run(ap.parse_args().scale)
