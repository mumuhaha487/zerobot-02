"""Assemble a compact experiment index and ordinary JSON trial records after scoring."""
import hashlib
import json
from pathlib import Path

from prepare import ROOT, read_locked
from score import ARMS, SEEDS, TASKS


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, v):
    p.write_text(json.dumps(v, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")


def summarize(directory):
    stat = read(directory / "statistics.json")
    env = read(directory / "environment.json")
    audit = read(directory / "language_audit.json")
    assert env["revision"] == audit["revision"]
    assert sha(directory / "model_lock.json") == audit["model_lock_sha256"] == stat["verification"]["model_lock_sha256"]
    assert sha(ROOT/"scripts"/"audit_language.py") == audit["audit_script_sha256"]
    for name, h in read(directory/"protocol.json")["script_sha256"].items():
        assert sha(ROOT/"scripts"/name) == h
    for arm, h in audit["checkpoint_sha256"].items():
        assert sha(directory/"weights"/f"T3_{arm}_101.pt") == h
    trials, summary = {}, {}
    for t in TASKS:
        locked_rows = read_locked(t, "test")
        by_id = {r["id"]:{k:r[k] for k in ("id", "pair", "block", "text", "body", "label", "utilities")} for r in locked_rows}
        for rec in by_id.values():
            rec["predictions"] = {}
        for arm in ARMS:
            for seed in SEEDS:
                p = directory/"predictions"/f"{t}_{arm}_{seed}.jsonl"
                assert sha(p) == stat["tasks"][t]["prediction_sha256"][p.name]
                for line in p.read_bytes().splitlines():
                    v = json.loads(line)
                    row = by_id[v["id"]]
                    row["predictions"].setdefault(arm, {})[seed] = {
                        "action":v["pred"], "score":v["score"], "utility":row["utilities"][v["pred"]], "extra_slots":v["kv_extra"]}
        trials[t] = list(by_id.values())
        summary[t] = {a:{k:stat["tasks"][t]["arms"][a][k]["mean"] for k in stat["tasks"][t]["arms"][a]}
                      for a in ARMS}
    save(directory/"trial_predictions.json", dict(model=env["repo"], revision=env["revision"], tasks=trials))
    logs = [read(p) for p in sorted((directory / "logs").glob("*.json")) if not p.name.endswith("_selection.json")]
    grads = [l["history"][0]["gradient_audit"] for l in logs]
    assert len(grads) == 30 and all(g["backbone_grad_tensors"] == g["backbone_trainable_parameters"] == 0 for g in grads)
    return dict(model=env["repo"], revision=env["revision"], fits=len(logs), trial_actions=sum(len(v)*15 for v in trials.values()),
                selected_epochs={t:read(directory/"logs"/f"{t}_selection.json")["selected_epoch"] for t in TASKS},
                weight_bytes=sum(p.stat().st_size for p in (directory/"weights").glob("*.pt")),
                by_arm_trainable_params={t:{a:next(l["trainable_parameters"] for l in logs if l["task"]==t and l["arm"]==a)
                                             for a in ARMS} for t in TASKS},
                m2_layer_indices=next(l["mid_layers"] for l in logs if l["arm"]=="m2"),
                hvs_decisions={t:stat["tasks"][t]["verdict"] for t in TASKS}, arm_means=summary,
                native_language=dict(mean_kl_gate=audit["priors"]["mean_kl_pass_all"],
                                     all_m2_logits_equal=audit["priors"]["m2_all_scored_logits_equal"],
                                     scan=audit["scan"]["contrasts"]),
                artifacts={n:sha(directory/n) for n in ("environment.json","protocol.json","model_lock.json","statistics.json",
                                     "language_audit.json","trial_predictions.json","swap_diagnostic.json","transfer.json","tables.md")})


if __name__ == "__main__":
    r = ROOT / "results"
    models = {s:summarize(d) for s,d in (("1.7B",r),("4B",r/"4b"))}
    save(r/"experiment.json", dict(models=models, release=read(r/"release_receipt.json")))
    print({s:(m["fits"],m["trial_actions"]) for s,m in models.items()})
