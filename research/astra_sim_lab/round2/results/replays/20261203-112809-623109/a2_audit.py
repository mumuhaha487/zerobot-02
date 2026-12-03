"""Read back all A2 blocks and independently rerun both ends of the seed range."""
import json
import math
import tempfile

import a2_run as a2


def main():
    data = json.loads((a2.OUT / "a2_metrics.json").read_text(encoding="utf-8"))
    lock = json.loads((a2.OUT / "a2_lock.json").read_text(encoding="utf-8"))
    rows = {(r["seed"], r["delay_ms"], r["arm"]): r for r in data["rows"]}
    assert len(rows) == 576 and data["lock_sha256"] == a2.digest(a2.OUT / "a2_lock.json")
    assert all(r[p]["alive_num"] == r[p]["hvs_den"] for r in rows.values() for p in ("train", "eval"))
    short = {}
    for delay in a2.DELAYS:
        pairs = [(rows[seed,delay,"short"], rows[seed,delay,"stabilizer"]) for seed in a2.FORMAL]
        short[delay] = {
            "e_ratio_theoretical": math.exp(-delay/20),
            "same_final_parameter_hash": sum(x["eval_audit"]["params_end"] == y["eval_audit"]["params_end"] for x,y in pairs),
            "same_comfort_count": sum(x["eval"]["hvs_num"] == y["eval"]["hvs_num"] for x,y in pairs),
        }
    replayed = 0
    with tempfile.TemporaryDirectory(prefix="zerobot-a2-audit-") as tmp:
        exe, build = a2.build(tmp)
        for seed in (a2.FORMAL[0], a2.FORMAL[-1]):
            for delay in a2.DELAYS:
                for rr in a2.block(exe, tmp, seed, delay, lock["selected_gain"]):
                    ref = rows[seed, delay, rr["arm"]]
                    for phase in ("train", "eval"):
                        assert rr[phase] == ref[phase]
                        for k in ("params_start", "params_end", "critic", "delta_high_count", "delta_circular_ac1_sum"):
                            assert rr[phase+"_audit"][k] == ref[phase+"_audit"][k]
                    replayed += 1
    audit = {"records":len(rows), "every_train_and_eval_window_alive":True, "short_vs_stabilizer":short,
             "recompiled_replay_exact_records":replayed, "replay_seeds":[a2.FORMAL[0],a2.FORMAL[-1]], **build}
    a2.write("audit", audit)
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
