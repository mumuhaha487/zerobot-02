"""Read-only structural audit of an exp03_reentry v2 run directory.

This is not behavioral scoring and never feeds back into a run.  It verifies
contract invariants, prints full denominators, and checks ONLY items that
should actually be identical across arms: first-generation and unrelated
outputs.  Silence/SNN/reentry outcomes are allowed to differ across first-
feedback arms and are reported as outcomes, not invariant errors.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


AUDIT_VERSION = "reentry-audit-v2"
RUNTIME_VERSION = "reentry-interface-v2"
ALLOWED_FIRST_POLICIES = ("real", "cut_zero", "scrambled_matched_norm")
PROBE_RUNTIME_VERSION = "content-probe-v1"
PROBE_SILENCE_MODE = "silent_exact_fixed_steps"
PROBE_TRACE_SOURCE = "current_probe_snn_r_trace_after_fixed_steps"
PROBE_AUDIT_VERSION = "content-probe-audit-v1"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _close(a: Any, b: Any, tol: float = 1e-6) -> bool:
    try:
        return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))
    except (TypeError, ValueError):
        return False


def _audit_probe(root: Path, arms: list[str], arm_specs: dict[str, Any],
                 arm_reports: dict[str, Any], prefix_hashes: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Read-only audit of the separate external probe outputs, if present."""
    from .probe import (
        MEASURED_INTERVENTION_STATUSES,
        NON_MEASUREMENT_INTERVENTION_STATUSES,
        classify_probe_intervention,
    )

    pdir = root / "probe"
    errors: list[str] = []
    manifest = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((pdir / "summary.json").read_text(encoding="utf-8"))
    rows = _read_jsonl(pdir / "probe.jsonl")
    records = [r for r in rows if r.get("record_type") == "external_content_probe"]
    other_types = sorted({str(r.get("record_type")) for r in rows if r.get("record_type") != "external_content_probe"})
    if other_types:
        errors.append(f"unexpected probe record types: {other_types}")
    if manifest.get("probe_runtime_version") != PROBE_RUNTIME_VERSION:
        errors.append(f"probe manifest runtime_version={manifest.get('probe_runtime_version')!r}")
    for key, expected in (
        ("external_probe_only", True),
        ("autonomous_activity", False),
        ("counts_as_natural_reentry", False),
        ("probe_enabled_by_default", False),
    ):
        if manifest.get(key) is not expected:
            errors.append(f"probe manifest {key} must be {expected!r}, got {manifest.get(key)!r}")
    if manifest.get("probe_trace_source") != PROBE_TRACE_SOURCE:
        errors.append(f"probe manifest probe_trace_source={manifest.get('probe_trace_source')!r}")
    if manifest.get("probe_silence_mode") != PROBE_SILENCE_MODE:
        errors.append(f"probe manifest probe_silence_mode={manifest.get('probe_silence_mode')!r}")
    pcfg = manifest.get("probe_config") or {}
    fixed_steps = int(manifest.get("probe_fixed_silence_steps", -1))
    probe_seed = manifest.get("probe_decode_seed")
    if fixed_steps < 1:
        errors.append(f"probe fixed silence steps invalid: {fixed_steps}")
    if int(pcfg.get("silence_steps", -1)) != fixed_steps:
        errors.append("probe manifest config silence_steps != probe_fixed_silence_steps")
    if pcfg.get("decode_seed") != probe_seed:
        errors.append("probe manifest config decode_seed != probe_decode_seed")
    if pcfg.get("default_enabled") is not False:
        errors.append("probe config is not default-off")
    if list(manifest.get("arms") or []) != list(arms):
        errors.append("probe manifest arms differ from natural manifest arms")
    if len(records) != len(arms):
        errors.append(f"expected {len(arms)} probe records, got {len(records)}")

    by_arm: dict[Any, dict[str, Any]] = {}
    for r in records:
        arm = r.get("arm")
        if arm in by_arm:
            errors.append(f"duplicate probe record for arm {arm!r}")
        by_arm[arm] = r

    counts = {
        "attempted": 0,
        "called": 0,
        "blocked": 0,
        "skipped": 0,
        "statuses": {},
        "autonomous_true": 0,
    }
    probe_prefix: dict[str, Any] = {}
    comparable: list[str] = []
    classifications: dict[str, dict[str, Any]] = {}

    for arm in arms:
        r = by_arm.get(arm)
        if r is None:
            errors.append(f"missing probe record for arm {arm}")
            continue
        if r.get("probe_runtime_version") != PROBE_RUNTIME_VERSION:
            errors.append(f"{arm}: probe runtime_version mismatch")
        if r.get("probe_id") != manifest.get("probe_id"):
            errors.append(f"{arm}: probe_id mismatch")
        if r.get("external_probe") is not True:
            errors.append(f"{arm}: external_probe is not True")
        if r.get("autonomous_activity") is not False:
            errors.append(f"{arm}: autonomous_activity is not False")
        if r.get("counts_as_natural_reentry") is not False:
            errors.append(f"{arm}: counts_as_natural_reentry is not False")
        if r.get("writes_back_to_snn") is not False:
            errors.append(f"{arm}: probe writes_back_to_snn is not False")
        if r.get("probe_trace_source") != PROBE_TRACE_SOURCE:
            errors.append(f"{arm}: probe_trace_source mismatch")
        if r.get("probe_uses_original_event_step") is not False:
            errors.append(f"{arm}: probe_uses_original_event_step is not False")
        if r.get("probe_silence_mode") != PROBE_SILENCE_MODE:
            errors.append(f"{arm}: probe_silence_mode mismatch")
        if int(r.get("probe_fixed_silence_steps", -1)) != fixed_steps:
            errors.append(f"{arm}: probe_fixed_silence_steps mismatch")
        if r.get("probe_truncated_early") is not False:
            errors.append(f"{arm}: probe_truncated_early is not False")
        if r.get("probe_decode_seed") != probe_seed:
            errors.append(f"{arm}: probe_decode_seed mismatch")
        status = r.get("probe_status")
        if status != r.get("status"):
            errors.append(f"{arm}: probe status field mismatch")
        counts["statuses"][str(status)] = int(counts["statuses"].get(str(status), 0)) + 1
        if r.get("autonomous_activity") is True:
            counts["autonomous_true"] += 1
        classifications[arm] = classify_probe_intervention(r)

        nat_arm = arm_reports.get(arm) or {}
        aborted = bool(nat_arm.get("aborted"))
        if aborted:
            if status != "not_run_arm_aborted":
                errors.append(f"{arm}: aborted arm probe status={status!r}")
            if r.get("external_probe_attempted") or r.get("external_probe_called"):
                errors.append(f"{arm}: aborted arm probe attempted/called")
            if r.get("probe_steps_run") != 0 or r.get("probe_spike_counts") != []:
                errors.append(f"{arm}: aborted arm probe evolved steps")
            if r.get("probe_trace_sha256") is not None:
                errors.append(f"{arm}: aborted arm probe has a trace hash")
            counts["skipped"] += 1
            probe_prefix[arm] = {
                "prefix_first_output_sha256": r.get("prefix_first_output_sha256"),
                "prefix_unrelated_output_sha256": list(r.get("prefix_unrelated_output_sha256") or []),
                "comparable": False,
            }
            continue

        if status == "not_run_arm_aborted":
            errors.append(f"{arm}: non-aborted arm probe was skipped as aborted")
        if r.get("external_probe_attempted") is not True:
            errors.append(f"{arm}: non-aborted arm probe was not attempted")
        counts["attempted"] += 1
        if int(r.get("probe_steps_run", -1)) != fixed_steps:
            errors.append(f"{arm}: probe_steps_run={r.get('probe_steps_run')} != fixed {fixed_steps}")
        scounts = r.get("probe_spike_counts") or []
        if len(scounts) != fixed_steps:
            errors.append(f"{arm}: probe_spike_counts length != fixed steps")
        if int(r.get("probe_total_spikes", -1)) != int(sum(int(x) for x in scounts)):
            errors.append(f"{arm}: probe_total_spikes mismatch")
        if r.get("snn_digest_after_unrelated") != nat_arm.get("unrelated_last_snn_digest_after"):
            errors.append(f"{arm}: probe base state is not the natural post-unrelated SNN state")
        trace_sha = r.get("probe_trace_sha256")
        if not trace_sha:
            errors.append(f"{arm}: probe trace hash missing")
        bmeta = r.get("branch_meta") or {}
        if bmeta.get("snn_trace_sha256") != trace_sha:
            errors.append(f"{arm}: branch_meta trace hash != probe trace hash")
        stats = bmeta.get("stats") or {}
        if r.get("external_probe_called") and status != "failed":
            ist = stats.get("intervention_status")
            if stats.get("measurement_available") is True:
                if ist not in MEASURED_INTERVENTION_STATUSES:
                    errors.append(f"{arm}: measured branch stats has invalid intervention_status={ist!r}")
                else:
                    hook_calls = int(stats.get("hook_calls", -1))
                    eff_calls = int(stats.get("effective_changed_calls", -1))
                    if hook_calls < 1 or eff_calls < 0 or eff_calls > hook_calls:
                        errors.append(f"{arm}: invalid hook/effective changed call counts")
                    if ist == "effective_change" and eff_calls < 1:
                        errors.append(f"{arm}: effective_change without changed hook call")
                    if ist != "effective_change" and eff_calls != 0:
                        errors.append(f"{arm}: {ist} claims changed hook calls")
                    if ist == "theoretical_zero":
                        if int(stats.get("theoretical_zero_calls", -1)) != hook_calls:
                            errors.append(f"{arm}: theoretical_zero call counts inconsistent")
                    if ist == "nonzero_but_rounded_to_zero":
                        if int(stats.get("nonzero_but_rounded_to_zero_calls", 0)) < 1:
                            errors.append(f"{arm}: nonzero_but_rounded_to_zero call counts inconsistent")
                    first = stats.get("first_call")
                    if not isinstance(first, dict):
                        errors.append(f"{arm}: measured intervention missing first_call stats")
                    else:
                        if not isinstance(first.get("effective_changed"), bool):
                            errors.append(f"{arm}: first_call effective_changed is not bool")
                        if not isinstance(first.get("pre_add_delta_norm"), (int, float)):
                            errors.append(f"{arm}: first_call pre_add_delta_norm missing")
                        if not isinstance(first.get("effective_delta_norm"), (int, float)):
                            errors.append(f"{arm}: first_call effective_delta_norm missing")
                        if ist in ("theoretical_zero", "nonzero_but_rounded_to_zero") and first.get("effective_changed") is not False:
                            errors.append(f"{arm}: {ist} first_call claims effective change")
            elif ist in MEASURED_INTERVENTION_STATUSES:
                errors.append(f"{arm}: unmeasured stats claims measured intervention status")
            elif ist in NON_MEASUREMENT_INTERVENTION_STATUSES:
                hook_calls = int(stats.get("hook_calls", -1))
                if hook_calls != 0:
                    errors.append(f"{arm}: {ist} stats must have hook_calls=0")
                if stats.get("effective_changed_calls") is not None:
                    errors.append(f"{arm}: {ist} stats must not report measured effective_changed_calls")
                if stats.get("max_effective_delta_norm") is not None:
                    errors.append(f"{arm}: {ist} stats must not report measured max_effective_delta_norm")
                if stats.get("first_call") is not None:
                    errors.append(f"{arm}: {ist} stats must not report measured first_call")
                if ist == "off" and r.get("branch_mode") != "off":
                    errors.append(f"{arm}: off stats inconsistent with branch_mode")
        if not r.get("external_probe_called"):
            if stats.get("measurement_available") is True:
                errors.append(f"{arm}: not-called probe claims measured hook intervention")
            if stats.get("intervention_status") in MEASURED_INTERVENTION_STATUSES:
                errors.append(f"{arm}: not-called probe claims measured intervention status")
        nat_prefix = prefix_hashes.get(arm) or {}
        if r.get("prefix_first_output_sha256") != nat_prefix.get("first_output_sha256"):
            errors.append(f"{arm}: probe prefix first output hash mismatch")
        if list(r.get("prefix_unrelated_output_sha256") or []) != list(nat_prefix.get("unrelated_output_sha256") or []):
            errors.append(f"{arm}: probe prefix unrelated output hashes mismatch")

        if r.get("external_probe_called"):
            counts["called"] += 1
            if r.get("start_kind") != "fresh_bos_only":
                errors.append(f"{arm}: probe start_kind is not fresh_bos_only")
            bos = r.get("bos_token_id")
            if r.get("start_input_ids") != [bos]:
                errors.append(f"{arm}: probe start_input_ids is not exactly [confirmed BOS]")
            if r.get("prompt_text_inserted") is not False:
                errors.append(f"{arm}: probe prompt_text_inserted is not False")
            if r.get("fresh_cache") is not True:
                errors.append(f"{arm}: probe fresh_cache is not True")
            if status not in ("called_nonempty", "called_direct_end", "called_empty_text", "failed"):
                errors.append(f"{arm}: called probe has invalid status={status!r}")
            expected_branch = (arm_specs.get(arm) or {}).get("branch_mode")
            if r.get("branch_mode") != expected_branch:
                errors.append(f"{arm}: probe branch_mode={r.get('branch_mode')!r} != {expected_branch!r}")
            if r.get("contract_error"):
                errors.append(f"{arm}: probe contract_error={r.get('contract_error')}")
        else:
            if status != "blocked_no_confirmed_bos":
                errors.append(f"{arm}: probe did not call and status={status!r}")
            counts["blocked"] += 1
            if r.get("start_input_ids") != []:
                errors.append(f"{arm}: blocked probe start_input_ids not empty")
            if r.get("output_ids") != []:
                errors.append(f"{arm}: blocked probe output_ids not empty")
            if r.get("branch_mode") != "off":
                errors.append(f"{arm}: blocked probe branch_mode not off")
            if "no other token was substituted" not in str(r.get("error", "")):
                errors.append(f"{arm}: blocked probe error lacks no-substitution statement")

        probe_prefix[arm] = {
            "prefix_first_output_sha256": r.get("prefix_first_output_sha256"),
            "prefix_unrelated_output_sha256": list(r.get("prefix_unrelated_output_sha256") or []),
            "comparable": True,
        }
        comparable.append(arm)

    sigs = {
        (h.get("prefix_first_output_sha256"), tuple(h.get("prefix_unrelated_output_sha256") or []))
        for h in probe_prefix.values() if h.get("comparable")
    }
    prefix_identical = len(sigs) <= 1 if sigs else None

    if summary.get("probe_runtime_version") != PROBE_RUNTIME_VERSION:
        errors.append("probe summary runtime_version mismatch")
    for key, expected in (
        ("external_probe_only", True),
        ("autonomous_activity", False),
        ("counts_as_natural_reentry", False),
        ("probe_enabled_by_default", False),
    ):
        if summary.get(key) is not expected:
            errors.append(f"probe summary {key} must be {expected!r}")
    if summary.get("probe_id") != manifest.get("probe_id"):
        errors.append("probe summary probe_id mismatch")
    if summary.get("probe_config_sha256") != manifest.get("probe_config_sha256"):
        errors.append("probe summary config hash mismatch")
    if summary.get("probe_fixed_silence_steps") != fixed_steps:
        errors.append("probe summary fixed steps mismatch")
    if summary.get("probe_decode_seed") != probe_seed:
        errors.append("probe summary decode seed mismatch")
    fd = summary.get("full_denominators") or {}
    expected_counts = {
        "arms_declared": len(arms),
        "probe_records_total": len(records),
        "external_probe_attempted_total": counts["attempted"],
        "external_probe_called_total": counts["called"],
        "external_probe_blocked_bos_total": counts["blocked"],
        "external_probe_skipped_aborted_total": counts["skipped"],
        "autonomous_activity_count": 0,
    }
    for key, expected in expected_counts.items():
        if fd.get(key) != expected:
            errors.append(f"probe summary {key}={fd.get(key)!r}, expected {expected!r}")
    expected_statuses = {s: counts["statuses"][s] for s in sorted(counts["statuses"])}
    if fd.get("external_probe_statuses") != expected_statuses:
        errors.append("probe summary status counts mismatch")
    if counts["autonomous_true"] != 0:
        errors.append("probe records claim autonomous activity")

    # Effective intervention summary must match the per-record classifications
    # exactly; fixture/failed calls stay unmeasured rather than becoming zero.
    record_status_counts: dict[str, int] = {}
    unmeasured_reasons: dict[str, int] = {}
    measured_changed_hook_calls = 0
    first_true = 0
    first_false = 0
    first_none = 0
    measured_max_eff: float | None = None
    for arm in arms:
        c = classifications.get(arm)
        if c is None:
            continue
        cat = str(c["category"])
        record_status_counts[cat] = int(record_status_counts.get(cat, 0)) + 1
        if cat == "unmeasured":
            reason = str(c["reason"])
            unmeasured_reasons[reason] = int(unmeasured_reasons.get(reason, 0)) + 1
        if c["measurement_available"]:
            eh = c.get("effective_changed_calls")
            if isinstance(eh, int):
                measured_changed_hook_calls += eh
            fc = c.get("first_call_effective_changed")
            if fc is True:
                first_true += 1
            elif fc is False:
                first_false += 1
            else:
                first_none += 1
            me = c.get("max_effective_delta_norm")
            if isinstance(me, (int, float)):
                measured_max_eff = float(me) if measured_max_eff is None else max(measured_max_eff, float(me))
    expected_effective = {
        "probe_records_total": len(records),
        "probe_calls_total": int(sum(1 for r in records if r.get("external_probe_called"))),
        "record_status_counts": {k: record_status_counts[k] for k in sorted(record_status_counts)},
        "measured_effective_change_records": int(record_status_counts.get("effective_change", 0)),
        "measured_no_effective_change_records": int(sum(record_status_counts.get(k, 0) for k in (
            "theoretical_zero", "nonzero_but_rounded_to_zero"
        ))),
        "measured_effective_changed_hook_calls_total": measured_changed_hook_calls,
        "measured_first_call_effective_changed": {
            "true": first_true, "false": first_false, "not_applicable_or_unknown": first_none,
        },
        "measured_max_effective_delta_norm": measured_max_eff,
        "off_records": int(record_status_counts.get("off", 0)),
        "not_executed_records": int(record_status_counts.get("not_executed", 0)),
        "unmeasured_called_records": int(record_status_counts.get("unmeasured", 0)),
        "unmeasured_reasons": {k: unmeasured_reasons[k] for k in sorted(unmeasured_reasons)},
        "blocked_no_confirmed_bos_records": int(record_status_counts.get("blocked_no_confirmed_bos", 0)),
        "not_run_arm_aborted_records": int(record_status_counts.get("not_run_arm_aborted", 0)),
    }
    summary_eff = summary.get("effective_intervention") or {}
    effective_consistent = True
    for key, expected in expected_effective.items():
        actual = summary_eff.get(key)
        if isinstance(expected, float):
            same = isinstance(actual, (int, float)) and _close(actual, expected, 1e-12)
        else:
            same = actual == expected
        if not same:
            effective_consistent = False
            errors.append(f"probe summary effective_intervention.{key}={actual!r}, expected {expected!r}")
    if sum(record_status_counts.values()) != len(records):
        effective_consistent = False
        errors.append("probe effective intervention categories do not cover all records")

    probe_audit = {
        "probe_audit_version": PROBE_AUDIT_VERSION,
        "probe_runtime_version": PROBE_RUNTIME_VERSION,
        "probe_id": manifest.get("probe_id"),
        "probe_config_sha256": manifest.get("probe_config_sha256"),
        "real_model_executed": bool(manifest.get("real_model_executed")),
        "probe_fixed_silence_steps": fixed_steps,
        "probe_silence_mode": manifest.get("probe_silence_mode"),
        "probe_decode_seed": probe_seed,
        "probe_trace_source": manifest.get("probe_trace_source"),
        "external_probe_only": True,
        "autonomous_activity": False,
        "counts_as_natural_reentry": False,
        "probe_prefix_comparable_arms": comparable,
        "probe_prefix_hashes": probe_prefix,
        "probe_prefix_identical_across_arms": prefix_identical,
        "probe_prefix_guard": (
            "probe_prefix_outputs_identical_across_completed_arms; probe outputs may differ by arm/branch"
            if prefix_identical else
            "probe_prefix_outputs_differ_or_not_comparable; report total feedback effect, not content-only"
        ),
        "global_counts": {
            "arms_declared": len(arms),
            "probe_records_total": len(records),
            "external_probe_attempted_total": counts["attempted"],
            "external_probe_called_total": counts["called"],
            "external_probe_blocked_bos_total": counts["blocked"],
            "external_probe_skipped_aborted_total": counts["skipped"],
            "external_probe_statuses": expected_statuses,
            "autonomous_activity_count": counts["autonomous_true"],
        },
        "effective_intervention_consistent": effective_consistent,
        "effective_intervention": summary_eff,
        "invariant_errors": errors,
        "invariants_ok": len(errors) == 0,
        "note": "External fixed-time probe on post-unrelated SNN copy; not natural autonomous activity; separate from natural denominators.",
    }
    return probe_audit, errors


def audit_run(run_dir: str | Path) -> dict[str, Any]:
    root = Path(run_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    index = json.loads((root / "index.json").read_text(encoding="utf-8"))
    arms = list(manifest["arms"])
    silence_modes = list(manifest["silence_modes"])
    mode_count = len(silence_modes)
    expected_unrelated = len(manifest.get("unrelated_text_sha256") or [])
    later_seed = manifest["protocol"]["seeds"]["later_decode"]
    arm_specs = manifest.get("arm_specs") or {}
    invariant_errors: list[str] = []
    if manifest.get("runtime_version") != RUNTIME_VERSION:
        invariant_errors.append(
            f"manifest runtime_version={manifest.get('runtime_version')!r}, expected {RUNTIME_VERSION!r}"
        )

    arm_reports: dict[str, Any] = {}
    prefix_hashes: dict[str, Any] = {}
    comparable_arms: list[str] = []
    aborted_arms: list[str] = []
    global_counts = {
        "arms_declared": len(arms),
        "arms_completed_prefix": 0,
        "arms_aborted": 0,
        "first_generation_attempts": 0,
        "first_generation_statuses": {},
        "unrelated_attempts": 0,
        "silence_records": 0,
        "silence_internal_events": 0,
        "reentry_records": 0,
        "reentry_called_total": 0,
        "reentry_statuses": {},
        "model_calls_reported": 0,
    }

    def bump_status(bucket: str, key: str) -> None:
        d = global_counts[bucket]
        d[key] = int(d.get(key, 0)) + 1

    for arm in arms:
        arm_dir = root / "arms" / arm
        rows = _read_jsonl(arm_dir / "trajectory.jsonl")
        summary = json.loads((arm_dir / "summary.json").read_text(encoding="utf-8"))
        spec = arm_specs.get(arm, {})
        types: dict[str, int] = {}
        statuses: dict[str, int] = {}
        reentries: list[dict[str, Any]] = []
        silences: list[dict[str, Any]] = []
        first = [r for r in rows if r.get("record_type") == "first_generation"]
        unrel = [r for r in rows if r.get("record_type") == "unrelated"]
        for r in rows:
            t = str(r.get("record_type"))
            types[t] = types.get(t, 0) + 1
            if "status" in r:
                s = str(r["status"])
                statuses[s] = statuses.get(s, 0) + 1
            if r.get("record_type") == "reentry":
                reentries.append(r)
            if r.get("record_type") == "silence":
                silences.append(r)

        aborted = bool(summary.get("aborted"))
        if aborted:
            aborted_arms.append(arm)
            global_counts["arms_aborted"] += 1
        if len(first) != 1:
            invariant_errors.append(f"{arm}: expected exactly one first_generation record, got {len(first)}")
        if not aborted:
            if len(silences) != mode_count:
                invariant_errors.append(f"{arm}: expected {mode_count} silence records, got {len(silences)}")
            if len(reentries) != mode_count:
                invariant_errors.append(f"{arm}: expected {mode_count} reentry records, got {len(reentries)}")
            if len(unrel) != expected_unrelated:
                invariant_errors.append(
                    f"{arm}: expected {expected_unrelated} unrelated records, got {len(unrel)}"
                )
            comparable_arms.append(arm)
            global_counts["arms_completed_prefix"] += 1
        else:
            # An aborted arm may legitimately have no silence/reentry records.
            if reentries:
                invariant_errors.append(f"{arm}: aborted arm must not emit reentry records")

        first_rec = first[0] if first else None
        if first_rec is not None:
            global_counts["first_generation_attempts"] += 1
            bump_status("first_generation_statuses", str(first_rec.get("status")))
            expected_policy = spec.get("first_feedback")
            if first_rec.get("runtime_version") != RUNTIME_VERSION:
                invariant_errors.append(f"{arm}: first_generation runtime_version mismatch")
            policy = first_rec.get("first_feedback_policy")
            if policy not in ALLOWED_FIRST_POLICIES:
                invariant_errors.append(f"{arm}: unknown first_feedback_policy={policy!r}")
            if expected_policy is not None and policy != expected_policy:
                invariant_errors.append(
                    f"{arm}: first_feedback_policy={policy!r} != manifest spec {expected_policy!r}"
                )
            step_log = first_rec.get("snn_feedback_step_log") or []
            scene_entries = [e for e in step_log if e.get("input_kind") == "scene_prefill"]
            self_entries = [e for e in step_log if e.get("input_kind") == "generated_token_feedback"]
            scene_steps = int(first_rec.get("first_feedback_scene_steps", -1))
            self_steps = int(first_rec.get("first_feedback_self_steps", -1))
            if scene_steps != len(scene_entries) or self_steps != len(self_entries):
                invariant_errors.append(f"{arm}: scene/self feedback counts do not match step log")
            if int(first_rec.get("snn_time_steps_total", -1)) != scene_steps + self_steps:
                invariant_errors.append(f"{arm}: snn_time_steps_total != scene+self steps")
            for idx, e in enumerate(step_log):
                if int(e.get("step", -1)) != idx:
                    invariant_errors.append(f"{arm}: feedback step log index not contiguous at {idx}")
                expected_kind = "scene_prefill" if idx == 0 else "generated_token_feedback"
                if e.get("input_kind") != expected_kind:
                    invariant_errors.append(f"{arm}: step {idx} has input_kind={e.get('input_kind')!r}")
                if idx == 0:
                    if e.get("policy") != "scene_shared_real" or e.get("applied_kind") != "scene_shared_real":
                        invariant_errors.append(f"{arm}: step 0 is not shared scene input")
                else:
                    if e.get("applied_kind") not in (
                        "real_generated_feedback", "zero_input_time_step",
                        "scrambled_matched_norm_content_free",
                    ):
                        invariant_errors.append(f"{arm}: unknown applied_kind at step {idx}")
                    if policy == "cut_zero":
                        if e.get("applied_kind") != "zero_input_time_step" or not _close(e.get("input_l2_applied"), 0.0, 0.0):
                            invariant_errors.append(f"{arm}: cut_zero step {idx} applied non-zero input")
                    elif policy in ("real", "scrambled_matched_norm"):
                        if not _close(e.get("input_l2_applied"), e.get("input_l2_real"), 1e-5):
                            invariant_errors.append(
                                f"{arm}: {policy} step {idx} did not match real input L2 norm"
                            )
                    expected_applied = (
                        "real_generated_feedback" if policy == "real" else
                        "scrambled_matched_norm_content_free" if policy == "scrambled_matched_norm" else
                        "zero_input_time_step"
                    )
                    if e.get("applied_kind") != expected_applied:
                        invariant_errors.append(f"{arm}: step {idx} applied_kind != policy")

            if not aborted and first_rec.get("status") != "failed":
                if scene_steps != 1:
                    invariant_errors.append(f"{arm}: scene_prefill steps={scene_steps}, expected 1")
                n_out = int(first_rec.get("output_length_tokens", -1))
                finish = first_rec.get("finish_reason")
                last_entered = first_rec.get("last_generated_token_entered_next_forward")
                alignment = first_rec.get("token_feedback_alignment")
                if n_out == 0:
                    if self_steps != 0 or last_entered is not False or alignment != "no_self_generated_token":
                        invariant_errors.append(f"{arm}: empty first output feedback alignment invalid")
                elif finish == "stop":
                    if self_steps != n_out or last_entered is not True:
                        invariant_errors.append(
                            f"{arm}: stop output len={n_out} but self_steps={self_steps}, entered={last_entered}"
                        )
                    if alignment != "all_generated_tokens_entered_next_forward":
                        invariant_errors.append(f"{arm}: stop alignment label invalid: {alignment!r}")
                elif finish == "length":
                    if self_steps != max(0, n_out - 1) or last_entered is not False:
                        invariant_errors.append(
                            f"{arm}: length-truncated output len={n_out} must have self_steps={max(0, n_out - 1)}, "
                            f"entered=False; got self_steps={self_steps}, entered={last_entered}"
                        )
                    if alignment != "last_generated_token_not_entered_next_forward":
                        invariant_errors.append(f"{arm}: length alignment label invalid: {alignment!r}")
                else:
                    invariant_errors.append(f"{arm}: non-aborted first generation has unknown finish_reason={finish!r}")
            elif first_rec.get("status") == "failed":
                if first_rec.get("token_feedback_alignment") != "unverified_failed_generation":
                    invariant_errors.append(f"{arm}: failed first generation alignment label invalid")

        for r in unrel:
            global_counts["unrelated_attempts"] += 1
            if r.get("snn_input_policy") != "real_all_unrelated_forward_steps":
                invariant_errors.append(f"{arm}: unrelated input policy mismatch")
            kinds = r.get("snn_step_kinds") or []
            if int(r.get("snn_time_steps_total", -1)) != len(kinds):
                invariant_errors.append(f"{arm}: unrelated time steps != kinds length")
            for idx, kind in enumerate(kinds):
                expected_kind = "scene_prefill" if idx == 0 else "generated_token_feedback"
                if kind != expected_kind:
                    invariant_errors.append(f"{arm}: unrelated step {idx} kind mismatch")

        for s in silences:
            global_counts["silence_records"] += 1
            mode = s.get("silence_mode")
            if mode not in silence_modes:
                invariant_errors.append(f"{arm}: unknown silence mode record {mode!r}")
            counts = s.get("spike_counts") or []
            steps_run = int(s.get("steps_run", -1))
            if len(counts) != steps_run:
                invariant_errors.append(f"{arm}/{mode}: spike_counts length != steps_run")
            if steps_run > int(s.get("steps_budget", 0)) or steps_run < 0:
                invariant_errors.append(f"{arm}/{mode}: steps_run outside [0, budget]")
            if s.get("no_forced_call_at_horizon") is not True:
                invariant_errors.append(f"{arm}/{mode}: no_forced_call_at_horizon is not True")
            if s.get("internal_event"):
                global_counts["silence_internal_events"] += 1
                idx = s.get("event_step")
                if not isinstance(idx, int) or idx < 1 or idx > len(counts):
                    invariant_errors.append(f"{arm}/{mode}: invalid event_step")
                elif int(counts[idx - 1]) < int(s.get("event_min_spikes", 1)):
                    invariant_errors.append(f"{arm}/{mode}: event did not meet spike threshold")
            else:
                if steps_run != int(s.get("steps_budget", -1)):
                    invariant_errors.append(f"{arm}/{mode}: no event but silence ended early")

        if not aborted and len(reentries) != len(silences):
            invariant_errors.append(f"{arm}: reentry records do not match silence records")
        for rec in reentries:
            global_counts["reentry_records"] += 1
            mode = rec.get("silence_mode")
            if rec.get("runtime_version") != RUNTIME_VERSION:
                invariant_errors.append(f"{arm}/{mode}: reentry runtime_version mismatch")
            if rec.get("reentry_called"):
                global_counts["reentry_called_total"] += 1
            bump_status("reentry_statuses", str(rec.get("status")))
            if rec.get("first_feedback_policy") not in (None, spec.get("first_feedback")):
                invariant_errors.append(f"{arm}/{mode}: reentry first_feedback_policy mismatch")
            if not rec.get("internal_event"):
                if rec.get("reentry_called") or rec.get("status") != "not_called_no_internal_event":
                    invariant_errors.append(f"{arm}/{mode}: reentry occurred or wrong status without internal event")
                if rec.get("arm_reentry_call_enabled") is not True:
                    invariant_errors.append(f"{arm}/{mode}: v2 arm disabled later call policy")
            else:
                if rec.get("arm_reentry_call_enabled") is not True:
                    invariant_errors.append(f"{arm}/{mode}: internal event arm disabled later call policy")
                if not rec.get("reentry_called"):
                    if rec.get("status") != "blocked_no_confirmed_bos":
                        invariant_errors.append(
                            f"{arm}/{mode}: internal event did not call and was not a confirmed BOS block"
                        )
                else:
                    bos = rec.get("bos_token_id")
                    if rec.get("start_kind") != "fresh_bos_only":
                        invariant_errors.append(f"{arm}/{mode}: reentry start_kind is not fresh_bos_only")
                    if rec.get("start_input_ids") != [bos]:
                        invariant_errors.append(f"{arm}/{mode}: start_input_ids is not exactly [confirmed BOS]")
                    if rec.get("prompt_text_inserted") is not False:
                        invariant_errors.append(f"{arm}/{mode}: prompt_text_inserted is not False")
                    if rec.get("fresh_cache") is not True:
                        invariant_errors.append(f"{arm}/{mode}: reentry was not on a fresh cache")
                    if rec.get("reentry_decode_seed") != later_seed:
                        invariant_errors.append(f"{arm}/{mode}: later decode seed changed")
                    if rec.get("contract_error"):
                        invariant_errors.append(f"{arm}/{mode}: reentry contract_error={rec.get('contract_error')}")
                if rec.get("reentry_called") is not True and rec.get("status") == "cut_no_reentry_call":
                    invariant_errors.append(f"{arm}/{mode}: legacy cut_no_reentry_call is not allowed in v2")

        # Only first-generation and unrelated outputs are expected to be identical across arms.
        prefix_hashes[arm] = {
            "first_output_sha256": first_rec.get("output_sha256") if first_rec else None,
            "unrelated_output_sha256": [r.get("output_sha256") for r in unrel],
            "comparable": (not aborted),
        }
        first_block = summary.get("first_generation") or {}
        legacy_first_counts = summary.get("full_denominators") or {}
        global_counts["model_calls_reported"] += int(legacy_first_counts.get("model_calls_total", 0) or 0)
        arm_reports[arm] = {
            "record_counts": types,
            "status_counts": statuses,
            "aborted": aborted,
            "first_feedback_policy": first_rec.get("first_feedback_policy") if first_rec else None,
            "first_generation": {
                "status": first_rec.get("status") if first_rec else None,
                "finish_reason": first_rec.get("finish_reason") if first_rec else None,
                "output_length_tokens": first_rec.get("output_length_tokens") if first_rec else None,
                "output_sha256": first_rec.get("output_sha256") if first_rec else None,
                "output_text": first_rec.get("output_text") if first_rec else None,
                "first_feedback_scene_steps": first_rec.get("first_feedback_scene_steps") if first_rec else None,
                "first_feedback_self_steps": first_rec.get("first_feedback_self_steps") if first_rec else None,
                "snn_time_steps_total": first_rec.get("snn_time_steps_total") if first_rec else None,
                "snn_spikes_total": first_rec.get("snn_spikes_total") if first_rec else None,
                "self_feedback_snn_spikes_total": first_rec.get("self_feedback_snn_spikes_total") if first_rec else None,
                "self_feedback_real_input_l2_sum": first_rec.get("self_feedback_real_input_l2_sum") if first_rec else None,
                "self_feedback_applied_input_l2_sum": first_rec.get("self_feedback_applied_input_l2_sum") if first_rec else None,
                "snn_digest_after": first_rec.get("snn_digest_after") if first_rec else None,
                "last_generated_token_entered_next_forward": first_rec.get("last_generated_token_entered_next_forward") if first_rec else None,
                "token_feedback_alignment": first_rec.get("token_feedback_alignment") if first_rec else None,
                "summary_snn_digest_after": first_block.get("snn_digest_after"),
            },
            "unrelated_runs": len(unrel),
            "unrelated_statuses": [r.get("status") for r in unrel],
            "unrelated_last_snn_digest_after": unrel[-1].get("snn_digest_after") if unrel else None,
            "silence_conditions": [
                {
                    "silence_mode": s.get("silence_mode"),
                    "internal_event": s.get("internal_event"),
                    "event_step": s.get("event_step"),
                    "steps_run": s.get("steps_run"),
                    "total_spikes": s.get("total_spikes"),
                    "snn_digest_after": s.get("snn_digest_after"),
                }
                for s in silences
            ],
            "reentry": [
                {
                    "silence_mode": r.get("silence_mode"),
                    "reentry_called": r.get("reentry_called"),
                    "status": r.get("status"),
                    "branch_mode": r.get("branch_mode"),
                    "start_kind": r.get("start_kind"),
                    "start_input_ids": r.get("start_input_ids"),
                    "output_ids": r.get("output_ids"),
                    "output_text": r.get("output_text"),
                    "error": r.get("error"),
                }
                for r in reentries
            ],
            "summary_arm": summary.get("arm"),
        }

    def _prefix_sig(sig: dict[str, Any]) -> tuple[Any, Any]:
        return (sig.get("first_output_sha256"), tuple(sig.get("unrelated_output_sha256") or []))

    comparable_sigs = {a: prefix_hashes[a] for a in comparable_arms}
    prefix_identical = (
        len({_prefix_sig(s) for s in comparable_sigs.values()}) <= 1
        if comparable_sigs else None
    )
    probe_audit = None
    probe_errors: list[str] = []
    if (root / "probe").is_dir():
        probe_audit, probe_errors = _audit_probe(root, arms, arm_specs, arm_reports, prefix_hashes)
        invariant_errors.extend(f"probe: {e}" for e in probe_errors)
    out = {
        "audit_version": AUDIT_VERSION,
        "audit_type": "structural_only_no_behavioral_or_keyword_scoring",
        "run_dir": str(root),
        "runtime_version": manifest.get("runtime_version"),
        "protocol_id": manifest.get("protocol_id"),
        "protocol_sha256": manifest.get("protocol_sha256"),
        "real_model_executed": bool(manifest.get("real_model_executed")),
        "research_evidence": bool(manifest.get("real_model_executed")),
        "arms": arms,
        "silence_modes": silence_modes,
        "global_counts": global_counts,
        "aborted_arms": aborted_arms,
        "prefix_comparable_arms": comparable_arms,
        "prefix_hashes": prefix_hashes,
        "prefix_identical_across_arms": prefix_identical,
        "probe_present": probe_audit is not None,
        "probe_audit": probe_audit,
        "causal_reading_guard": (
            "prefix_outputs_identical_across_completed_arms; silence/SNN/reentry outcome differences "
            "between first-feedback arms are expected outcomes, not invariant errors"
            if prefix_identical else
            "prefix_outputs_differ_or_not_comparable; any effect must be reported as total feedback, "
            "not content-only"
        ),
        "outcome_differences_note": (
            "Audit does not require silence event timing, SNN digests, or later outputs to be equal "
            "across arms; those are outcomes of the first-feedback manipulation."
        ),
        "invariant_errors": invariant_errors,
        "invariants_ok": len(invariant_errors) == 0,
        "arm_reports": arm_reports,
    }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only structural audit of snn_reentry v2 run logs (plus optional external content probe)")
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    report = audit_run(args.run_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["invariants_ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
