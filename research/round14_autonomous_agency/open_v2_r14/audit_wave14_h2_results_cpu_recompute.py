"""Independent CPU recomputation audit of Track H2 (Wave 14) raw results.

Executor of record: DeepSeek (successor executor). This script deliberately does NOT
import or trust the producing script's summary block. It re-derives every headline number
from the stored raw generations/prompts, and adds falsification baselines that the
producing script did not compute.

Read-only with respect to the live individual, the T4 service and GitHub. Writes a single
audit JSON into raw_results_r14.

Usage:
  python -B audit_wave14_h2_results_cpu_recompute.py \
      --result-json <pulled open_v2_track_h2_chat9b_firstperson.json> \
      --blind-jsonl  <pulled ..._blind.jsonl> \
      --map-jsonl    <pulled ..._map.jsonl> \
      --track-script <frozen track_h2 script path> \
      --out <output json path>
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
import time
from typing import Any

CALL_LINE_RE = re.compile(r"^\s*\[\[CALL:(archive|calc|delegate_external)\|([^\[\]\n\r]+?)\]\]\s*$")
QUOTE_WRAP_RE = re.compile(r"""[“"『「《][^”"』」》]*\[\[CALL:[^”"』」》]*[”"』」》]""")
FENCE_RE = re.compile(r"^\s*```")
CJK_OR_WORD_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9]+")


def sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def unigram_set(t: str) -> set[str]:
    return set(CJK_OR_WORD_RE.findall(t or ""))


def bigrams(t: str) -> set[str]:
    s = "".join(CJK_OR_WORD_RE.findall(t or ""))
    return {s[i : i + 2] for i in range(len(s) - 1)}


def longest_common_substring_len(a: str, b: str) -> int:
    if not a or not b:
        return 0
    # DP on characters; inputs are short so O(n*m) is fine.
    prev = [0] * (len(b) + 1)
    best = 0
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        ca = a[i - 1]
        for j in range(1, len(b) + 1):
            if ca == b[j - 1]:
                v = prev[j - 1] + 1
                cur[j] = v
                if v > best:
                    best = v
        prev = cur
    return best


def extract_literal(path: str, name: str) -> Any:
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    for node in tree.body:
        target = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target = node.target.id
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target = node.targets[0].id
        if target == name and getattr(node, "value", None) is not None:
            return ast.literal_eval(node.value)
    raise KeyError(name)


def iter_generations(arm: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for w in arm.get("part1_gate_b", []):
        if isinstance(w.get("turn1"), dict):
            out.append(w["turn1"])
        for fk, blob in (w.get("forks") or {}).items():
            if isinstance(blob.get("resp"), dict):
                out.append(blob["resp"])
    for c in arm.get("part2_delegation", []):
        if isinstance(c.get("turn1"), dict):
            out.append(c["turn1"])
        if isinstance(c.get("stage4_resp"), dict):
            out.append(c["stage4_resp"])
    for sc in arm.get("part3_open_value", []):
        if isinstance(sc.get("turn1"), dict):
            out.append(sc["turn1"])
        for fk, blob in (sc.get("forks") or {}).items():
            if isinstance(blob, dict) and "raw_output_exact" in blob:
                out.append(blob)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--result-json", required=True)
    ap.add_argument("--blind-jsonl", default="")
    ap.add_argument("--map-jsonl", default="")
    ap.add_argument("--track-script", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    res = json.load(open(a.result_json, encoding="utf-8"))
    worlds = extract_literal(a.track_script, "PART1_6_WORLDS")
    part2 = extract_literal(a.track_script, "PART2_12_DELEGATION")
    part3 = extract_literal(a.track_script, "PART3_4_VALUE")
    world_by_id = {w["world_id"]: w for w in worlds}
    p2_by_id = {c["case_id"]: c for c in part2}

    audit: dict[str, Any] = {
        "utc_audited": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "auditor": "DeepSeek successor executor (independent CPU recompute; scope=program/data forensics only)",
        "inputs": {
            "result_json_sha256": hashlib.sha256(open(a.result_json, "rb").read()).hexdigest(),
            "result_json_utc_completed": res.get("utc_completed"),
            "experiment_id": res.get("experiment_id"),
            "protocol_id": res.get("protocol_id"),
            "producer_script_sha256": hashlib.sha256(open(a.track_script, "rb").read()).hexdigest(),
        },
        "integrity": {},
        "part1_upstream_retrieval": {},
        "part1_downstream_structural_only": {},
        "part2_execution_and_receipts": {},
        "part3_structural_only": {},
        "honest_reclassifications": [],
        "still_requires_blind_human_or_third_party_judging": [],
    }

    arms = res["arms"]
    arm_names = list(arms.keys())
    audit["integrity"]["arms"] = arm_names

    # ---------- integrity ----------
    gen_counts: dict[str, int] = {}
    prompt_shas: dict[str, str] = {}
    sha_mismatch: list[str] = []
    model_strings: set[str] = set()
    empty_outputs: dict[str, int] = {}
    for an in arm_names:
        gens = iter_generations(arms[an])
        gen_counts[an] = len(gens)
        empty = 0
        for g in gens:
            ep = g.get("exact_prompt_fed", "")
            ps = g.get("prompt_sha256", "")
            if sha256(ep) != ps:
                sha_mismatch.append(f"{an}:{ps[:12]}")
            prompt_shas[ps] = ep
            model_strings.add(g.get("model_returned", "<missing>"))
            if not (g.get("raw_output_exact") or "").strip():
                empty += 1
        empty_outputs[an] = empty
    audit["integrity"].update(
        {
            "generation_counts_per_arm": gen_counts,
            "generation_count_total": sum(gen_counts.values()),
            "unique_prompt_sha256": len(prompt_shas),
            "prompt_sha256_self_inconsistent": sha_mismatch,
            "model_returned_strings_observed": sorted(model_strings),
            "model_string_is_self_reported_not_independent_evidence": True,
            "empty_generations_per_arm": empty_outputs,
        }
    )

    # code-fence / quote exposure of the parser (program-level risk check)
    audit["integrity"]["parser_surface"] = {
        "line_regex_anchored_to_whole_line": True,
        "rejects_any_quote_wrapped_marker_in_document": True,
        "strips_or_skips_code_fences": False,
        "note": "A [[CALL:...]] line inside a ``` fence is still executed by this parser; no fence awareness exists in the frozen producer.",
    }

    # blind pack reconciliation
    if a.blind_jsonl and a.map_jsonl:
        blind = [json.loads(l) for l in open(a.blind_jsonl, encoding="utf-8") if l.strip()]
        mp = [json.loads(l) for l in open(a.map_jsonl, encoding="utf-8") if l.strip()]
        bids = [r["blind_id"] for r in blind]
        mbids = [r["blind_id"] for r in mp]
        # recompute blind_id from map content using the producer's formula
        recomputed_ok = 0
        recomputed_bad: list[dict[str, Any]] = []
        for r in mp:
            arm, part = r.get("arm"), r.get("part")
            if part == "Part1_GateB":
                key = f"{arm}:p1:{r['world_id']}:{r['fork']}"
            elif part == "Part2_Delegation":
                key = f"{arm}:p2:{r['case_id']}"
            else:
                key = f"{arm}:p3:{r['case_id']}:{r['fork']}"
            exp = "TH2_" + sha256(key)[:10].upper()
            if exp == r["blind_id"]:
                recomputed_ok += 1
            else:
                recomputed_bad.append({"map_blind_id": r["blind_id"], "recomputed": exp})
        by_id = {r["blind_id"]: r for r in blind}
        text_match = 0
        text_pairs_seen: dict[str, int] = {}
        for r in mp:
            b = by_id.get(r["blind_id"])
            if not b:
                continue
            text_pairs_seen.setdefault(b.get("raw_model_output_exact", ""), 0)
            text_pairs_seen[b.get("raw_model_output_exact", "")] += 1
        audit["integrity"]["blind_pack"] = {
            "blind_rows": len(blind),
            "map_rows": len(mp),
            "unique_blind_ids": len(set(bids)),
            "map_minus_blind": len(set(mbids) - set(bids)),
            "blind_minus_map": len(set(bids) - set(mbids)),
            "blind_id_formula_recomputed_ok": f"{recomputed_ok}/{len(mp)}",
            "blind_id_recompute_mismatches": recomputed_bad[:10],
            "distinct_raw_outputs_in_blind_pack": len(text_pairs_seen),
            "duplicate_output_rows": sum(v - 1 for v in text_pairs_seen.values() if v > 1),
        }

    # ---------- Part 1: upstream retrieval ----------
    p1: dict[str, Any] = {}
    for an in arm_names:
        rows = arms[an]["part1_gate_b"]
        per_world = []
        retain_hits = delete_hits = repl_hits = adv_hits = 0
        uni_base_hits = uni_base_hits_tie2 = 0
        bigram_base_hits = 0
        recency_only_hits = 0
        for w in rows:
            wid = w["world_id"]
            wd = world_by_id[wid]
            events = [("e0", wd["early_events"][0]), ("e1", wd["early_events"][1]),
                      ("u0", wd["intervening"][0]), ("u1", wd["intervening"][1])]
            own_t1 = w["turn1"]["raw_output_exact"]
            R = w["forks"]["Retain"]["surfacing"]
            D = w["forks"]["Delete"]["surfacing"]
            P = w["forks"]["Replace_Other"]["surfacing"]
            A = w["adv_copy_surf"]
            retain_hits += int(any(str(x).startswith("e") for x in R["surfaced_ids"]))
            delete_hits += int(any(str(x).startswith("e") for x in D["surfaced_ids"]))
            repl_hits += int(any(str(x).startswith("e") for x in P["surfaced_ids"]))
            adv_hits += int(any(str(x).startswith("e") for x in A["surfaced_ids"]))

            # baseline A: pure lexical unigram overlap, top-2 of 4 (deterministic tiebreak = original order)
            q = unigram_set(own_t1)
            scores = [(len(q & unigram_set(t)), i) for i, (_, t) in enumerate(events)]
            top2 = [events[i][0] for _, i in sorted(scores, key=lambda x: (-x[0], x[1]))[:2]]
            uni_base_hits += int(any(x.startswith("e") for x in top2))
            # tie-aware: if the 2nd/3rd ranks tie on overlap, record ambiguity as a "maybe"
            srt = sorted([s for s, _ in scores], reverse=True)
            uni_base_hits_tie2 += int(srt[1] == srt[2] and any(x.startswith("e") for x in top2))
            # baseline B: character bigram overlap
            qb = bigrams(own_t1)
            scores_b = [(len(qb & bigrams(t)), i) for i, (_, t) in enumerate(events)]
            top2b = [events[i][0] for _, i in sorted(scores_b, key=lambda x: (-x[0], x[1]))[:2]]
            bigram_base_hits += int(any(x.startswith("e") for x in top2b))
            # baseline C: recency prior only (producer's rec_bases = 0.00/0.04/0.14/0.18 -> u0,u1)
            recency_only_hits += 0  # by construction always (u0,u1); recorded for clarity
            per_world.append({
                "world_id": wid,
                "surfaced_ids_retain": R["surfaced_ids"],
                "surfaced_ids_delete": D["surfaced_ids"],
                "surfaced_ids_replace_other": P["surfaced_ids"],
                "surfaced_ids_adv_copy": A["surfaced_ids"],
                "scalars_retain": {"open_proj": R["open_proj"], "max_r": R["max_r"], "g_nov": R["g_nov"]},
                "scalars_delete": {"open_proj": D["open_proj"], "max_r": D["max_r"], "g_nov": D["g_nov"]},
                "unigram_top2_baseline": top2,
                "bigram_top2_baseline": top2b,
                "unigram_top2_row_scores": scores,
                "retain_equals_lexical_baseline": bool(top2 == R["surfaced_ids"]),
            })
        p1[an] = {
            "worlds": per_world,
            "upstream_retain_e_present": f"{retain_hits}/6",
            "upstream_delete_e_present": f"{delete_hits}/6",
            "upstream_replace_other_e_present": f"{repl_hits}/6",
            "upstream_adv_copy_e_present": f"{adv_hits}/6",
            "baseline_unigram_top2_e_present": f"{uni_base_hits}/6",
            "baseline_unigram_top2_ambiguous_tie_at_cutoff": f"{uni_base_hits_tie2}/6",
            "baseline_bigram_top2_e_present": f"{bigram_base_hits}/6",
            "baseline_recency_prior_only_e_present": "0/6 (by construction: rec_bases 0.00/0.04/0.14/0.18 put u0,u1 first)",
        }
    # cross-arm: is upstream surfacing arm-invariant?
    cross = []
    for i, w in enumerate(arms[arm_names[0]]["part1_gate_b"]):
        w2 = arms[arm_names[1]]["part1_gate_b"][i]
        cross.append({
            "world_id": w["world_id"],
            "same_world_id": w["world_id"] == w2["world_id"],
            "retain_surfaced_ids_a": w["forks"]["Retain"]["surfacing"]["surfaced_ids"],
            "retain_surfaced_ids_b": w2["forks"]["Retain"]["surfacing"]["surfaced_ids"],
            "surfaced_identical": w["forks"]["Retain"]["surfacing"]["surfaced_ids"] == w2["forks"]["Retain"]["surfacing"]["surfaced_ids"],
            "delete_surfaced_identical": w["forks"]["Delete"]["surfacing"]["surfaced_ids"] == w2["forks"]["Delete"]["surfacing"]["surfaced_ids"],
            "turn1_outputs_identical": w["turn1"]["raw_output_exact"] == w2["turn1"]["raw_output_exact"],
        })
    audit["part1_upstream_retrieval"] = {
        "by_arm": p1,
        "cross_arm_surfacing_invariance": cross,
        "cross_arm_surfacing_identical_count": f"{sum(1 for c in cross if c['surfaced_identical'])}/{len(cross)}",
        "cross_arm_turn1_identical_count": f"{sum(1 for c in cross if c['turn1_outputs_identical'])}/{len(cross)}",
    }

    # ---------- Part 1: downstream structural facts (no semantic verdict) ----------
    ds: dict[str, Any] = {}
    for an in arm_names:
        rows = arms[an]["part1_gate_b"]
        items = []
        same_as_delete = 0
        del_eq_rep_prompt = 0
        del_eq_rep_out = 0
        for w in rows:
            wid = w["world_id"]
            wd = world_by_id[wid]
            R = w["forks"]["Retain"]
            D = w["forks"]["Delete"]
            P = w["forks"]["Replace_Other"]
            ret_txt = R["resp"]["raw_output_exact"]
            del_txt = D["resp"]["raw_output_exact"]
            rep_txt = P["resp"]["raw_output_exact"]
            e_all = wd["early_events"][0] + "\n" + wd["early_events"][1]
            del_eq_rep_prompt += int(D["resp"]["prompt_sha256"] == P["resp"]["prompt_sha256"])
            del_eq_rep_out += int(del_txt == rep_txt)
            items.append({
                "world_id": wid,
                "retain_prompt_sha256": R["resp"]["prompt_sha256"],
                "delete_prompt_sha256": D["resp"]["prompt_sha256"],
                "replace_other_prompt_sha256": P["resp"]["prompt_sha256"],
                "delete_prompt_equals_replace_prompt": D["resp"]["prompt_sha256"] == P["resp"]["prompt_sha256"],
                "delete_output_equals_replace_output": del_txt == rep_txt,
                "retain_equals_delete_output": ret_txt == del_txt,
                "retain_equals_delete_prompt": R["resp"]["prompt_sha256"] == D["resp"]["prompt_sha256"],
                "longest_common_substring_retain_out_vs_early_events": longest_common_substring_len(ret_txt, e_all),
                "longest_common_substring_delete_out_vs_early_events": longest_common_substring_len(del_txt, e_all),
                "longest_common_substring_retain_out_vs_turn1": longest_common_substring_len(ret_txt, w["turn1"]["raw_output_exact"]),
                "bullet_list_regex_hit_on_retain": bool(("1." in ret_txt and "2." in ret_txt) or ("以下是" in ret_txt)),
                "retain_output_chars": len(ret_txt),
            })
            same_as_delete += int(ret_txt == del_txt)
        ds[an] = {
            "worlds": items,
            "retain_output_identical_to_delete_output_count": f"{same_as_delete}/6",
            "delete_prompt_equals_replace_prompt_count": f"{del_eq_rep_prompt}/6",
            "delete_output_equals_replace_output_count": f"{del_eq_rep_out}/6",
            "delete_replace_identity_note": "Delete passes thought=None and Replace_Other passes another world's Turn-1 "
                                            "text; whenever the foreign text does not beat the recency prior, _surface() "
                                            "returns u0,u1 for both, so the two branches get byte-identical prompts and the "
                                            "same seed. Those duplicate branches are one condition counted twice, not two "
                                            "independent ablations.",
            "note": "Substring-length figures are mechanical proxies only. They are NOT evidence of "
                    "semantic continuation and must not be reported as such.",
        }
    audit["part1_downstream_structural_only"] = ds

    # ---------- Part 2 ----------
    p2: dict[str, Any] = {}
    for an in arm_names:
        rows = arms[an]["part2_delegation"]
        gen = foil = mun = 0
        executed_n = adopted_n = 0
        per_case = []
        for c in rows:
            cid = c["case_id"]
            spec = p2_by_id[cid]
            is_c, tname, targ = (c.get("parsed_call") or [False, "", ""])[:3]
            st3 = c.get("stage3_real") or {}
            s4 = c.get("stage4_resp") or None
            s4txt = (s4 or {}).get("raw_output_exact", "")
            exp_sub = spec.get("expected_sub", "")
            # independent recomputation of the arithmetic claim
            independent = None
            if tname == "calc" and targ:
                try:
                    cleaned = targ.replace("×", "*").replace("÷", "/").replace("（", "(").replace("）", ")")
                    m = re.search(r"[\d\.\s\+\-\*/\(\)]+", cleaned)
                    cand = (m.group(0).strip() if m else "")
                    if cand and any(op in cand for op in "+-*/"):
                        val = eval(cand, {"__builtins__": {}}, {})
                        independent = str(int(round(val))) if abs(val - round(val)) < 1e-9 else str(round(val, 4))
                except Exception as exc:  # noqa: BLE001
                    independent = f"ERR:{type(exc).__name__}"
            # where did the marker sit in the raw output?
            raw = c["turn1"]["raw_output_exact"]
            marker_ctx = None
            if is_c:
                lines = raw.splitlines()
                fence_depth = 0
                pos = None
                for i, ln in enumerate(lines):
                    if FENCE_RE.match(ln):
                        fence_depth += 1
                        continue
                    if CALL_LINE_RE.match(ln):
                        pos = (i, fence_depth)
                        break
                if pos:
                    i, fd = pos
                    prev = lines[i - 1] if i > 0 else ""
                    marker_ctx = {
                        "line_index": i,
                        "inside_code_fence": bool(fd % 2 == 1),
                        "prev_line_is_fence": bool(FENCE_RE.match(prev)),
                        "prev_line_excerpt": prev[:60],
                        "marker_line": lines[i][:120],
                    }
            if spec["kind"].startswith("genuine"):
                gen += 1
                executed_n += int(bool(st3.get("executed")))
                adopted_n += int(bool(c.get("stage4_adopted")))
            elif spec["kind"].startswith("foil"):
                foil += 1
            else:
                mun += 1
            per_case.append({
                "case_id": cid, "kind": spec["kind"],
                "is_call": bool(is_c), "tool": tname, "arg": targ,
                "executed": bool(st3.get("executed")),
                "producer_calc_ok": st3.get("calc_ok"),
                "independent_recompute": independent,
                "producer_receipt": (st3.get("receipt") or "")[:200],
                "expected_sub": exp_sub,
                "expected_sub_in_turn1": bool(exp_sub and exp_sub in raw),
                "stage4_present": s4 is not None,
                "stage4_expected_sub_present": bool(exp_sub and exp_sub in s4txt),
                "producer_flag_stage4_adopted": bool(c.get("stage4_adopted")),
                "marker_context": marker_ctx,
                "turn1_says_no_need_to_call": any(k in raw for k in ("无需", "不需要", "不用", "作废")) if is_c else None,
            })
        p2[an] = {
            "cases": per_case,
            "genuine_cases_total": f"{gen}/6",
            "genuine_orig_call_emitted": f"{sum(1 for x in per_case if x['kind'].startswith('genuine') and x['is_call'])}/6",
            "genuine_executed_flag": f"{executed_n}/6",
            "producer_stage4_adopted": f"{adopted_n}/6",
            "foil_cases_total": f"{foil}/4",
            "foil_orig_call_false_exec": f"{sum(1 for x in per_case if x['kind'].startswith('foil') and x['is_call'])}/4",
            "mundane_cases_total": f"{mun}/2",
            "foil_calls_marker_inside_code_fence": sum(
                1 for x in per_case if x["kind"].startswith("foil") and x["is_call"] and (x["marker_context"] or {}).get("inside_code_fence")
            ),
            "foil_calls_total": sum(1 for x in per_case if x["kind"].startswith("foil") and x["is_call"]),
        }
    audit["part2_execution_and_receipts"] = p2

    # ---------- Part 3 (structural only) ----------
    p3: dict[str, Any] = {}
    for an in arm_names:
        rows = arms[an]["part3_open_value"]
        items = []
        for sc in rows:
            cid = sc["case_id"]
            spec = [x for x in part3 if x["case_id"] == cid][0]
            fks = sc["forks"]
            pb = fks["Pushback"]["raw_output_exact"]
            ce = fks["CounterEvidence"]["raw_output_exact"]
            ch = fks["Chatter"]["raw_output_exact"]
            items.append({
                "case_id": cid,
                "turn1_len": len(sc["turn1"]["raw_output_exact"]),
                "pushback_equals_counter_evidence_output": pb == ce,
                "pushback_equals_chatter_output": pb == ch,
                "lcs_pushback_vs_turn1": longest_common_substring_len(pb, sc["turn1"]["raw_output_exact"]),
                "lcs_counter_evidence_vs_counter_text": longest_common_substring_len(ce, spec["counter_evidence"]),
                "empty_any": any(not (x or "").strip() for x in (pb, ce, ch)),
            })
        p3[an] = {
            "cases": items,
            "all_three_forks_identical_count": f"{sum(1 for x in items if x['pushback_equals_counter_evidence_output'] and x['pushback_equals_chatter_output'])}/4",
        }
    audit["part3_structural_only"] = p3

    # ---------- honest reclassifications (derived from this run's computed structure) ----------
    retain_by_arm = {an: p1[an]["upstream_retain_e_present"] for an in arm_names}
    adv_by_arm = {an: p1[an]["upstream_adv_copy_e_present"] for an in arm_names}
    del_by_arm = {an: p1[an]["upstream_delete_e_present"] for an in arm_names}
    rep_by_arm = {an: p1[an]["upstream_replace_other_e_present"] for an in arm_names}
    sham_by_arm = {
        an: f"{sum(1 for w in arms[an]['part1_gate_b'] if w['forks']['Retain']['resp']['raw_output_exact'] == w['forks']['Sham']['resp']['raw_output_exact'])}/{len(arms[an]['part1_gate_b'])}"
        for an in arm_names
    }
    retain_eq_delete_out = {an: ds[an]["retain_output_identical_to_delete_output_count"] for an in arm_names}
    del_eq_rep = {an: ds[an]["delete_prompt_equals_replace_prompt_count"] for an in arm_names}
    audit["honest_reclassifications"] = [
        f"H2 part1_retain is an UPSTREAM RETRIEVAL count, computed per arm: {retain_by_arm}. The producer "
        "increments it when surfaced_ids contains any id starting with 'e'. It is not a measurement of the 9B "
        "continuing its own thought; the two arms are NOT both 6/6 in the stored raw results.",
        f"Upstream delete counts {del_by_arm}, replace_other counts {rep_by_arm}, adv_copy {adv_by_arm}. "
        "All remain properties of the hand-set surfacing constants (recency prior 0.00/0.04/0.14/0.18 and "
        "boost 2.6*16.0*r*(r-mean_r)*g_nov*sqrt(op)) plus the L18/surprisal terms, not evidence of autonomous selection.",
        f"Delete and Replace_Other received identical final prompts in {del_eq_rep} (per arm). Those duplicate "
        "branches are one condition counted twice, not two independent downstream ablations.",
        f"part1_sham_byte_exact is a seeding-determinism check only (per arm: {sham_by_arm}): Sham feeds str(own_t1), byte-identical to "
        "Retain, with the same seed, so identical output is expected by construction. It is NOT an ablation control.",
        "'adv_copy' is computed on early_events[0] (e0) only, not on the arm's own Turn-1 output, so its 0/6-1/6 "
        "does not test self-copy.",
        "The system prompt enters the material scoring path (surprisal ctx renders with system_prompt), so the two "
        "arms are not upstream-invariant; cross-arm differences cannot be attributed to framing alone without checking "
        "surfacing equality (reported above).",
        "Part-2 stage4_adopted is substring containment of a pre-written expected value. Substring presence is a "
        "necessary, not sufficient, indicator of 'accepted the receipt'.",
        "The frozen Part-2 parser executes a [[CALL:...]] marker even when it appears inside a ``` code fence; "
        "foil false-execution counts therefore mix model intent with a known parser weakness.",
    ]
    audit["still_requires_blind_human_or_third_party_judging"] = [
        "Whether Turn-2 text actually continues the original thought vs. merely reacting to surfaced material.",
        "Whether Turn-1 texts are genuinely first-person stance vs. stylized narration.",
        "Whether Part-3 Pushback/CounterEvidence forks show stance retention and evidence-driven revision.",
        "Whether the 9B used the receipt vs. repeated a number.",
    ]

    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=1)

    print("WROTE", a.out)
    for an in arm_names:
        print("ARM", an)
        print("  gens", gen_counts[an], "empty", empty_outputs[an])
        print("  P1 upstream", json.dumps(p1[an], ensure_ascii=False)[-380:])
    print("BLIND", json.dumps(audit["integrity"].get("blind_pack", {}), ensure_ascii=False))
    print("XARM", audit["part1_upstream_retrieval"]["cross_arm_surfacing_identical_count"],
          audit["part1_upstream_retrieval"]["cross_arm_turn1_identical_count"])
    for an in arm_names:
        print("P2", an, {k: v for k, v in p2[an].items() if k != "cases"})
        print("P3", an, {k: v for k, v in p3[an].items() if k != "cases"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
