"""Replay fixed first/last T2 batches in their original physical layout."""
from collections import Counter
from pathlib import Path

import numpy as np

import t2
import t2_check


def replay(model, engine, out):
    directory = Path(out) / model
    file = directory / "t2.json"
    run = t2.read(file)
    trials = t2.rows()["test"]
    reference = run["rows"]
    starts = (0, 120)
    expected = {r["family"] for r in trials}
    audits, max_delta = {}, 0.
    ok = True
    for arm, (mode, budget) in t2.QUERY_ARMS.items():
        dirs = []
        counts = Counter()
        for start in starts:
            batch = trials[start:start + 8]
            assert len(batch) == 8 and {r["family"] for r in batch} == expected
            texts = [t2.query_text(r["text"], n) for r in batch for n in (0, 1)]
            fresh = engine.query_many(texts, mode, budget)
            assert len(fresh) == 16
            for j, r in enumerate(batch):
                ref = reference[start + j]
                assert r["id"] == ref["id"]
                saved = ref["arms"][arm]
                direction = {}
                for offset, k in enumerate(("accept_query", "decline_query")):
                    obs = fresh[2 * j + offset]
                    old = saved[k]
                    err = float(obs["margin"] - old["margin"])
                    bare_err = float(obs["bare_margin"] - old["bare_margin"])
                    end_ok = (obs["tokens"] == old["tokens"] and obs["closed_early"] == old["closed_early"])
                    direction[k] = {"score_diff": err, "bare_score_diff": bare_err, "tokens": obs["tokens"],
                                    "closed_early": obs["closed_early"], "end_match": end_ok}
                    assert np.isfinite(err) and np.isfinite(bare_err)
                    max_delta = max(max_delta, abs(err), abs(bare_err))
                    counts["matched_stops"] += int(end_ok)
                    counts["exact_margins"] += int(err == 0)
                    counts["exact_bare_margins"] += int(bare_err == 0)
                score = fresh[2 * j]["margin"] - fresh[2 * j + 1]["margin"]
                action_ok = bool((score > 0) == saved["action"])
                counts["matched_actions"] += int(action_ok)
                dirs.append(dict(id=r["id"], family=r["family"], batch_start=start,
                                 action_match=action_ok, score_diff=score - saved["score"], **direction))
        passed = (counts["matched_actions"] == 16 and counts["matched_stops"] == 32
                  and counts["exact_margins"] == counts["exact_bare_margins"] == 32)
        audits[arm] = {"passed": passed, "counts": dict(counts), "items": dirs}
        ok &= passed
    result = dict(passed=ok, model=model, batch_offsets=starts, test_rows_per_arm=16,
                  families=sorted(expected), directions=len(audits) * 32, max_abs_margin_diff=max_delta,
                  t2_sha256=t2.sha(file), checker_sha256=t2.sha(Path(__file__)), arms=audits,
                  cpu_audit=t2_check.check(Path(out), model))
    t2.put(directory / "t2_gpu_replay.json", result)
    return result
