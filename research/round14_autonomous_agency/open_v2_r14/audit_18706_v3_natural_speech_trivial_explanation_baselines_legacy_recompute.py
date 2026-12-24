"""Isolated fixed copy of the historical 18706 v3 natural-speech baseline audit.

The committed `audit_18706_v3_natural_speech_trivial_explanation_baselines.py` contains a
syntax error from an abandoned containment edit inside the recurrence loop (lines 124-159).
This file reconstructs the pre-edit legacy logic that produced
`raw_results_r14/open_v2_18706_v3_natural_speech_baselines_audit.json`, runs it read-only on
the same frozen snapshot, and writes a separate recomputed output for diffing.

Read-only with respect to live DB and services. No network, no model calls.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import time
from collections import Counter
from typing import Any

TOK_RE = re.compile(r"[一-鿿]|[A-Za-z0-9]+")


def bigrams(s: str) -> set[str]:
    t = "".join(TOK_RE.findall(s or ""))
    return {t[i : i + 2] for i in range(len(t) - 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    con = sqlite3.connect("file:" + a.snapshot.replace("\\", "/") + "?mode=ro", uri=True)
    meta = dict(con.execute("select key, value from meta_v2").fetchall())
    events = con.execute(
        "select seq_id, tick, source, content, archive_detail from events_v2 order by seq_id"
    ).fetchall()
    speeches = con.execute(
        "select tick, raw_model_output_exact, surfaced_ids_json, program_interpretation_json "
        "from decisions_v2 where outcome_bucket='open_natural_speech_recorded' order by tick"
    ).fetchall()
    buckets = con.execute(
        "select outcome_bucket, count(*) from decisions_v2 group by outcome_bucket order by 2 desc"
    ).fetchall()
    con.close()

    texts = [(int(t), (x or "").strip()) for t, x, _, _ in speeches]
    ev = [(int(s), int(t), src, c, d) for s, t, src, c, d in events]

    out: dict[str, Any] = {
        "utc_audited": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "snapshot": a.snapshot,
        "individual_id": meta.get("individual_id"),
        "software_version": meta.get("software_version"),
        "monotonic_tick": meta.get("monotonic_tick"),
        "events_total": len(ev),
        "max_event_tick": max(t for _, t, _, _, _ in ev) if ev else None,
        "natural_speeches_total": len(texts),
        "outcome_buckets": {k: v for k, v in buckets},
        "speech_text_repetition": {},
        "input_proximity": {},
        "recurrence_without_new_input": {},
        "notes": [],
    }

    norm = [re.sub(r"[\s，。？！、：,.?!:]+", "", t) for _, t in texts]
    c = Counter(norm)
    top = c.most_common(12)
    out["speech_text_repetition"] = {
        "distinct_exact_texts": len(c),
        "distinct_over_total": f"{len(c)}/{len(norm)}",
        "rows_that_are_exact_repeats_of_an_earlier_row": sum(v - 1 for v in c.values() if v > 1),
        "top_repeated_texts": [{"text": k, "count": v} for k, v in top],
        "share_covered_by_top10_templates": round(
            sum(v for _, v in c.most_common(10)) / max(1, len(norm)), 4
        ),
    }

    prox = []
    for tick, txt in texts:
        prior = [e for e in ev if e[1] <= tick]
        if not prior:
            continue
        _, et, src, content, detail = prior[-1]
        j = jaccard(bigrams(txt), bigrams(content + " " + (detail or "")))
        prox.append(
            {
                "tick": tick,
                "event_tick": et,
                "event_source": src,
                "bigram_jaccard_with_last_event": round(j, 4),
            }
        )
    if prox:
        js = sorted(p["bigram_jaccard_with_last_event"] for p in prox)
        out["input_proximity"] = {
            "n": len(prox),
            "median_jaccard_with_last_event": js[len(js) // 2],
            "p90": js[int(len(js) * 0.9)],
            "share_with_jaccard_ge_0.05": round(sum(1 for x in js if x >= 0.05) / len(js), 4),
            "share_with_zero_overlap": round(sum(1 for x in js if x == 0.0) / len(js), 4),
            "per_speech": prox,
        }

    look_at = ["血压计", "实体键", "鼠标", "键盘", "游戏", "微软", "华为", "价格", "闪存", "开车"]
    rec = []
    for kw in look_at:
        hits = [(t, x) for t, x in texts if kw in x]
        if len(hits) < 2:
            continue
        for i in range(1, len(hits)):
            t0, t1 = hits[i - 1][0], hits[i][0]
            between = [e for e in ev if t0 < e[1] <= t1]
            fresh = [e for e in between if kw in (e[3] + (e[4] or ""))]
            rec.append(
                {
                    "keyword": kw,
                    "earlier_tick": t0,
                    "later_tick": t1,
                    "ticks_between": t1 - t0,
                    "intervening_events": len(between),
                    "intervening_events_mentioning_keyword": len(fresh),
                    "recurrence_without_fresh_material": len(fresh) == 0,
                }
            )
    out["recurrence_without_new_input"] = {
        "cases": rec,
        "recurrences_total": len(rec),
        "recurrences_with_no_fresh_material": sum(
            1 for r in rec if r["recurrence_without_fresh_material"]
        ),
        "caveat": "Keyword recurrence is a screening signal only. A hit still has to be checked against "
        "the exact 9B input and against the possibility that the canned repertoire simply "
        "re-fires the same stock phrase; it is not by itself evidence of L2.",
    }
    out["notes"] = [
        "speech_text_repetition measures resampling of a small stock-phrase repertoire; a high repeat "
        "share supports the 'canned reaction' alternative explanation for gate-A claims.",
        "input_proximity measures overlap with the immediately preceding external feed item; high overlap "
        "supports 'reactive to designated input' (L0) rather than self-initiated enquiry.",
        "No L2/L3 claim is made by this script.",
    ]

    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("WROTE", a.out)
    print("speeches", len(texts), "recurrences", len(rec), "no_fresh", out["recurrence_without_new_input"]["recurrences_with_no_fresh_material"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
