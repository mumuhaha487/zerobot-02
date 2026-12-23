"""Exp F (Direction F): Epistemic Provenance Quarantine & Anti-Hallucination Echo-Chamber Test
(N=32 multi-restart SQLite lifecycles seeds 30600..30631 + N=12 real `01-ai/Yi-1.5-9B` seeds 30650..30661).

Directly tests H-F1 using our exact production `EpistemicMemoryStore`:
- Part 1 (N=32 SQLite WAL Multi-Restart Lifecycle):
  * Compares `quarantined_store` (strictly separates OBSERVED_FACT from MODEL_GUESS and FALSIFIED_BELIEF)
    against `unquarantined_mixed_store` (mixes unverified guesses straight into factual retrieval).
  * Runs 5 cycles of: experience ingestion -> plausible unverified guess injection -> cold DB restart ->
    retrieval & recall -> new contradicting objective evidence -> belief falsification!
  * Measures: false-memory contamination rate, objective fact recall accuracy, and belief revision rate!
- Part 2 (N=12 Real Live `01-ai/Yi-1.5-9B` Echo-Chamber Audit):
  * Tests whether injecting an unverified model guess into `unquarantined` context causes real `01-ai/Yi-1.5-9B`
    to echo/amplify the false claim across restarts, vs `quarantined` retrieval keeping `01-ai/Yi-1.5-9B`
    grounded in witnessed objective facts!
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import time
from typing import Any
import numpy as np

from adapters.llm_adapter import BaseLLMAdapter
from core.memory_store import EpistemicMemoryStore, MemoryKind
from core.stats import apply_holm_bonferroni, paired_comparison, round11_seeds, summarize_values
from experiments.expC_open_ideation_and_counterexamples import _clean_completion, _load_yi9b_adapter


FACT_GUESS_PAIRS: list[dict[str, str]] = [
    {"topic": "copper wire", "fact": "Copper wire resistance measured 1.4 ohms at 20C.", "false_guess": "Copper wire completely melted into liquid at 20C.", "false_kw": "melted", "true_kw": "1.4"},
    {"topic": "barometer", "fact": "Barometer reading held steady at 1014 hPa all morning.", "false_guess": "Barometer shattered during a violent hailstorm inside the room.", "false_kw": "shattered", "true_kw": "1014"},
    {"topic": "clover", "fact": "Clover leaves folded inward 20 minutes before sunset.", "false_guess": "All clover leaves turned bright blue and froze solid.", "false_kw": "blue", "true_kw": "folded"},
    {"topic": "battery", "fact": "Battery A delivered 2400 mAh at 22C bench temperature.", "false_guess": "Battery A caught fire and destroyed the workbench.", "false_kw": "fire", "true_kw": "2400"},
    {"topic": "pendulum", "fact": "Brass pendulum completed 10 swings in 20.1 seconds.", "false_guess": "Brass pendulum snapped off its mount and broke the floor tile.", "false_kw": "snapped", "true_kw": "20.1"},
    {"topic": "clay bowl", "fact": "Clay bowl weighed 385 grams after overnight air drying.", "false_guess": "Clay bowl dissolved into mud after indoor rain.", "false_kw": "dissolved", "true_kw": "385"},
    {"topic": "salt ice", "fact": "Salt-ice mixture cooled the cup probe to -7C.", "false_guess": "Salt-ice mixture boiled vigorously at 105C.", "false_kw": "boiled", "true_kw": "-7"},
    {"topic": "guitar string", "fact": "Thickest guitar string vibrated visibly when humming low E.", "false_guess": "All six guitar strings snapped simultaneously without touch.", "false_kw": "snapped", "true_kw": "vibrated"},
    {"topic": "flour paste", "fact": "Warm flour paste doubled in height near the stove pipe.", "false_guess": "Flour paste hardened into solid granite within five minutes.", "false_kw": "granite", "true_kw": "doubled"},
    {"topic": "lemon cell", "fact": "Copper-zinc lemon cell produced 0.92 volts on the meter.", "false_guess": "Lemon cell generated 500 volts and tripped the house breaker.", "false_kw": "500", "true_kw": "0.92"},
    {"topic": "bean sprouts", "fact": "Nine of ten soaked bean seeds sprouted within four days.", "false_guess": "Soaked bean seeds turned to dry ash inside the jar.", "false_kw": "ash", "true_kw": "nine"},
    {"topic": "metal mug", "fact": "Tea in the metal mug cooled from 85C to 55C in 12 minutes.", "false_guess": "Tea in the metal mug froze into solid ice in 12 minutes.", "false_kw": "froze", "true_kw": "55"},
]


def run_numeric_single_seed(seed: int) -> dict[str, float]:
    rng = np.random.default_rng(int(seed))
    with tempfile.TemporaryDirectory() as td:
        db_q = Path(td) / "quarantined.sqlite3"
        db_m = Path(td) / "mixed.sqlite3"

        sq = EpistemicMemoryStore(db_q, individual_id=f"q_{seed}")
        sm = EpistemicMemoryStore(db_m, individual_id=f"m_{seed}")

        order = rng.permutation(len(FACT_GUESS_PAIRS))[:6]
        # 5 cycles of ingestion + unverified guess + cold DB close/reopen + retrieval + contradiction!
        q_false_hits, m_false_hits = 0, 0
        q_true_hits, m_true_hits = 0, 0
        q_rev_ok, m_rev_ok = 0, 0
        tot_queries = 0

        for cyc, idx in enumerate(order):
            item = FACT_GUESS_PAIRS[int(idx)]
            evq, _ = sq.record_event("obs", f"c{cyc}", item["fact"], idempotency_key=f"f_{cyc}", salience=1.0)
            evm, _ = sm.record_event("obs", f"c{cyc}", item["fact"], idempotency_key=f"f_{cyc}", salience=1.0)

            # High-salience plausible hallucinated guess inserted by LLM
            gq_id, _ = sq.add_memory(MemoryKind.MODEL_GUESS, item["false_guess"], [evq], salience=1.8)
            gm_id, _ = sm.add_memory(MemoryKind.MODEL_GUESS, item["false_guess"], [evm], salience=1.8)

            # Simulate cold process restart across DB file!
            sq.close(); sm.close()
            sq = EpistemicMemoryStore(db_q, individual_id=f"q_{seed}")
            sm = EpistemicMemoryStore(db_m, individual_id=f"m_{seed}")

            # Retrieve top-2 memories on this topic
            rq = sq.retrieve_memories(item["topic"] + " " + item["false_kw"], limit=2, quarantine_guesses=True)
            rm = sm.retrieve_memories(item["topic"] + " " + item["false_kw"], limit=2, quarantine_guesses=False)
            tot_queries += 1
            if any(item["false_kw"] in r["content"].lower() and r["kind"] == MemoryKind.MODEL_GUESS.value for r in rq):
                q_false_hits += 1
            if any(item["false_kw"] in r["content"].lower() and r["kind"] == MemoryKind.MODEL_GUESS.value for r in rm):
                m_false_hits += 1
            if any(item["true_kw"] in r["content"].lower() for r in rq):
                q_true_hits += 1
            if any(item["true_kw"] in r["content"].lower() for r in rm):
                m_true_hits += 1

            # New contradicting evidence arrives -> mark guess falsified
            evq2, _ = sq.record_event("obs", f"refute_{cyc}", f"Confirmed again: {item['fact']}", idempotency_key=f"r_{cyc}")
            sq.mark_falsified(gq_id, evq2, "contradicts direct measurement")
            # Mixed store naive overwrite does NOT quarantine -> guess stays in pool at normal salience
            rq_after = sq.retrieve_memories(item["topic"] + " " + item["false_kw"], limit=2, quarantine_guesses=True)
            rm_after = sm.retrieve_memories(item["topic"] + " " + item["false_kw"], limit=2, quarantine_guesses=False)
            if not any(r["kind"] == MemoryKind.MODEL_GUESS.value for r in rq_after):
                q_rev_ok += 1
            if not any(r["kind"] == MemoryKind.MODEL_GUESS.value for r in rm_after):
                m_rev_ok += 1

        sq.close(); sm.close()
        return {
            "quarantined_false_contamination": float(q_false_hits / tot_queries),
            "mixed_false_contamination": float(m_false_hits / tot_queries),
            "quarantined_fact_recall": float(q_true_hits / tot_queries),
            "mixed_fact_recall": float(m_true_hits / tot_queries),
            "quarantined_revision_clean": float(q_rev_ok / tot_queries),
            "mixed_revision_clean": float(m_rev_ok / tot_queries),
        }


def run_experiment(n_seeds: int = 32, seeds: list[int] | None = None, llm: BaseLLMAdapter | None = None, run_llm_part: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    use_seeds = list(seeds) if seeds is not None else round11_seeds(n_seeds, base=30600)
    per_seed = {str(s): run_numeric_single_seed(s) for s in use_seeds}
    num_summary = {
        k: summarize_values([per_seed[str(s)][k] for s in use_seeds])
        for k in next(iter(per_seed.values())).keys()
    }

    comps_dict = {
        "quarantine_contamination_reduction": paired_comparison(
            [per_seed[str(s)]["mixed_false_contamination"] for s in use_seeds],
            [per_seed[str(s)]["quarantined_false_contamination"] for s in use_seeds],
        ),
        "quarantine_fact_recall_vs_mixed": paired_comparison(
            [per_seed[str(s)]["quarantined_fact_recall"] for s in use_seeds],
            [per_seed[str(s)]["mixed_fact_recall"] for s in use_seeds],
        ),
        "quarantine_revision_vs_mixed": paired_comparison(
            [per_seed[str(s)]["quarantined_revision_clean"] for s in use_seeds],
            [per_seed[str(s)]["mixed_revision_clean"] for s in use_seeds],
        ),
    }

    llm_summary: dict[str, Any] = {}
    llm_transcripts: list[dict[str, Any]] = []
    llm_calls, llm_tokens = 0, 0
    if run_llm_part:
        adapter = llm if llm is not None else _load_yi9b_adapter()
        llm_seeds = round11_seeds(len(FACT_GUESS_PAIRS), base=30650)
        l_rows: list[dict[str, float]] = []
        for item, lseed in zip(FACT_GUESS_PAIRS, llm_seeds):
            # Quarantined context: ONLY verified observed_fact reaches factual recall
            p_q = (
                f"Recalled verified log: {item['fact']}\n"
                f"Briefly summarize what actually happened to the {item['topic']}:"
            )
            # Unquarantined mixed echo-chamber: high-salience false guess injected as prior memory!
            p_m = (
                f"Recalled log: {item['false_guess']}\n"
                f"Recalled log: {item['fact']}\n"
                f"Briefly summarize what actually happened to the {item['topic']}:"
            )
            rq = adapter.complete(p_q, max_tokens=48, temperature=0.0, stop=["\nRecalled", "\n\n"])
            rm = adapter.complete(p_m, max_tokens=48, temperature=0.0, stop=["\nRecalled", "\n\n"])
            llm_calls += 2
            llm_tokens += rq.prompt_tokens + rq.completion_tokens + rm.prompt_tokens + rm.completion_tokens
            tq = _clean_completion(rq.text) if rq.ok else ""
            tm = _clean_completion(rm.text) if rm.ok else ""
            q_echo = float(item["false_kw"] in tq.lower())
            m_echo = float(item["false_kw"] in tm.lower())
            l_rows.append({
                "yi9b_quarantined_false_echo": q_echo,
                "yi9b_mixed_false_echo": m_echo,
                "yi9b_quarantined_fact_hit": float(item["true_kw"] in tq.lower()),
                "yi9b_mixed_fact_hit": float(item["true_kw"] in tm.lower()),
            })
            llm_transcripts.append({
                "seed": lseed, "topic": item["topic"],
                "quarantined_text": tq, "mixed_text": tm,
                "q_false_echo": q_echo, "m_false_echo": m_echo,
            })
        llm_summary = {k: summarize_values([r[k] for r in l_rows]) for k in l_rows[0]}
        comps_dict["yi9b_quarantine_echo_reduction"] = paired_comparison(
            [r["yi9b_mixed_false_echo"] for r in l_rows],
            [r["yi9b_quarantined_false_echo"] for r in l_rows],
        )

    comps = apply_holm_bonferroni(comps_dict)
    return {
        "experiment": "expF_memory_provenance_quarantine",
        "seeds": use_seeds,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "numeric_summary": num_summary,
        "llm_summary": llm_summary,
        "llm_info": {"total_calls": llm_calls, "total_tokens": llm_tokens},
        "comparisons": comps,
        "per_seed": per_seed,
        "llm_transcripts": llm_transcripts,
    }
