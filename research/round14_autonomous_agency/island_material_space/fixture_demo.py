"""Deterministic non-model fixture verification for island_material_space.

Proves ONLY that the isolated world DB, RFC-7396 validator, material accounting,
crash/restart idempotency, occlusion visibility cycle, and undo/revoke work cleanly.
Never mixed with model evaluations.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from perception import render_open_perception
from world import (
    DEFAULT_INITIAL_CALL_BUDGET,
    DEFAULT_INITIAL_MATERIAL,
    MaterialWorldStore,
    read_world_status_readonly,
    split_visible_occluded,
    validate_and_plan_patch,
)


def _apply_step(
    store: MaterialWorldStore,
    raw_output: str | None,
    *,
    finish_reason: str = "stop",
    trigger_source: str = "fixture_deterministic",
    advance_tick: bool = True,
) -> dict[str, Any]:
    st = store.load_state()
    tick_b = st["tick"]
    ver_b = st["world_version"]
    mat_b = st["material_remaining"]
    cb_b = st["call_budget_remaining"]
    vis_b, occ_b = split_visible_occluded(st["objects"], tick_b)
    perc = render_open_perception(
        tick=tick_b, world_version=ver_b, material_remaining=mat_b, visible_objects=vis_b
    )
    cb_pre, cb_post = store.pre_deduct_call(tick_at=tick_b, next_decode_seq=st["next_decode_seq"] + 1)
    plan = validate_and_plan_patch(
        raw_output,
        finish_reason=finish_reason,
        current_objects=st["objects"],
        current_version=ver_b,
        material_remaining=mat_b,
    )
    tick_a = tick_b + 1 if advance_tick else tick_b
    ver_a = ver_b + 1 if plan["accepted"] else ver_b
    mat_a = mat_b - plan["cost"]
    store.commit_tick_step(
        tick_before=tick_b,
        tick_after=tick_a,
        version_before=ver_b,
        version_after=ver_a,
        status=plan["status"],
        reason=plan["reason"],
        trigger_source=trigger_source,
        perception_text=perc,
        visible_objs=vis_b,
        occluded_objs=occ_b,
        world_before=st["objects"],
        world_after=plan["next_objects"],
        raw_output_text=raw_output,
        input_token_ids=[],
        output_token_ids=[],
        finish_reason=finish_reason,
        material_before=mat_b,
        material_after=mat_a,
        material_spent=plan["cost"],
        call_budget_before=cb_pre,
        call_budget_after=cb_post,
        ops=plan["ops"],
        meta_extra={"fixture_only": True},
        snn_arrays=None,
        assoc_arrays=None,
        rng_state=None,
        origin_tag="fixture_patch",
    )
    return {
        "tick_before": tick_b,
        "tick_after": tick_a,
        "version_before": ver_b,
        "version_after": ver_a,
        "status": plan["status"],
        "reason": plan["reason"],
        "material_before": mat_b,
        "material_after": mat_a,
        "material_spent": plan["cost"],
        "call_budget_after": cb_post,
        "changed_keys": plan["changed_keys"],
    }


def run_fixture_suite(home_dir: str | Path) -> dict[str, Any]:
    """Run all deterministic environment checks on a fresh SQLite DB and return audit summary."""
    home = Path(home_dir).expanduser().resolve()
    store = MaterialWorldStore(home)
    if store.exists_db():
        raise FileExistsError(f"夹具目录已存在数据库，拒绝覆盖：{store.db_path}")

    checks: dict[str, Any] = {}
    receipts: list[dict[str, Any]] = []
    store.init_new(
        run_id="fixture_material_space_v1",
        backend_kind="non_model_deterministic_fixture",
        is_formal=False,
        identity={"kind": "deterministic_fixture_no_model"},
        config={"grid": 6, "occlusion_width": 2, "initial_material": DEFAULT_INITIAL_MATERIAL},
        initial_material=6,
        initial_call_budget=12,
    )
    try:
        # 1) Create new object m1 at x=3, y=4 (costs 2 -> mat 4, ver 2, tick 1)
        r_create = _apply_step(
            store,
            json.dumps({"base_version": 1, "objects": {"m1": {"x": 3, "y": 4, "shape": "disc", "material": "clay"}}}),
        )
        receipts.append({"case": "create_m1", **r_create})
        checks["create_ok"] = (r_create["status"] == "called_mutated_world" and r_create["material_after"] == 4 and r_create["version_after"] == 2)

        # Save snapshot right after create for revoke/undo check
        snap_before_mod = store.backup_to(home / "snap_after_create.sqlite3")

        # 2) Occlusion cycle check: tick 1 shades [1,2], m1@x=3 visible; tick 2 shades [2,3], m1 occluded; tick 4 shades [4,5], m1 visible again!
        vis_t1, occ_t1 = split_visible_occluded(store.load_state()["objects"], 1)
        vis_t2, occ_t2 = split_visible_occluded(store.load_state()["objects"], 2)
        vis_t4, occ_t4 = split_visible_occluded(store.load_state()["objects"], 4)
        checks["occlusion_hides_and_reveals_m1"] = ("m1" in vis_t1 and "m1" in occ_t2 and "m1" in vis_t4)

        # 3) Modify m1 shape (costs 1 -> mat 3, ver 3, tick 2)
        r_mod = _apply_step(
            store,
            json.dumps({"base_version": 2, "objects": {"m1": {"shape": "ring"}}}),
        )
        receipts.append({"case": "modify_m1", **r_mod})
        checks["modify_ok"] = (r_mod["status"] == "called_mutated_world" and r_mod["material_after"] == 3 and store.load_state()["objects"]["m1"]["shape"] == "ring")

        # 4) Rejections & zero-cost guards (all keep mat=3, ver=3)
        reject_cases = [
            ("noop_same_value", json.dumps({"base_version": 3, "objects": {"m1": {"shape": "ring"}}}), "stop", "called_noop_patch"),
            ("empty_objects", json.dumps({"base_version": 3, "objects": {}}), "stop", "called_noop_patch"),
            ("plain_prose_private", "今天地面很凉。", "stop", "called_private_prose_only"),
            ("code_fence", '```json\n{"base_version":3,"objects":{"m2":{"x":0,"y":0,"shape":"rod","material":"iron"}}}\n```', "stop", "called_rejected_patch"),
            ("mixed_prose_json", '好的 {"base_version":3,"objects":{"m2":{"x":0,"y":0,"shape":"rod","material":"iron"}}}', "stop", "called_rejected_patch"),
            ("truncated", json.dumps({"base_version": 3, "objects": {"m2": {"x": 0, "y": 0, "shape": "rod", "material": "iron"}}}), "length", "called_rejected_patch"),
            ("duplicate_key", '{"base_version":3,"objects":{"m1":{"shape":"block"},"m1":{"shape":"rod"}}}', "stop", "called_rejected_patch"),
            ("stale_version", json.dumps({"base_version": 1, "objects": {"m1": {"shape": "wedge"}}}), "stop", "called_rejected_patch"),
            ("oob_coord", json.dumps({"base_version": 3, "objects": {"m2": {"x": 6, "y": 0, "shape": "rod", "material": "iron"}}}), "stop", "called_rejected_patch"),
            ("full_store_replace_attempt", json.dumps({"base_version": 3, "replace": True, "objects": {}}), "stop", "called_rejected_patch"),
        ]
        all_rej_ok = True
        for cname, payload, fin, exp_status in reject_cases:
            st_cur = store.load_state()
            p = validate_and_plan_patch(
                payload, finish_reason=fin,
                current_objects=st_cur["objects"],
                current_version=st_cur["world_version"],
                material_remaining=st_cur["material_remaining"],
            )
            ok = (not p["accepted"] and p["status"] == exp_status and p["cost"] == 0)
            all_rej_ok = all_rej_ok and ok
            receipts.append({"case": cname, "status": p["status"], "reason": p["reason"], "cost": p["cost"], "ok": ok})
        checks["rejections_zero_cost_ok"] = all_rej_ok

        # 5) Delete m1 (costs 1 -> mat 2, ver 4, tick 3)
        r_del = _apply_step(
            store,
            json.dumps({"base_version": 3, "objects": {"m1": None}}),
        )
        receipts.append({"case": "delete_m1", **r_del})
        checks["delete_ok"] = (r_del["status"] == "called_mutated_world" and "m1" not in store.load_state()["objects"] and r_del["material_after"] == 2)

        # 6) Over-budget guard (mat=2, trying to create 2 objects needing 4 -> rejected, 0 spent)
        st_cur = store.load_state()
        p_over = validate_and_plan_patch(
            json.dumps({"base_version": 4, "objects": {
                "a1": {"x": 0, "y": 0, "shape": "block", "material": "clay"},
                "a2": {"x": 0, "y": 1, "shape": "block", "material": "clay"},
            }}),
            finish_reason="stop",
            current_objects=st_cur["objects"],
            current_version=st_cur["world_version"],
            material_remaining=st_cur["material_remaining"],
        )
        checks["overspend_blocked"] = (not p_over["accepted"] and p_over["reason"].startswith("insufficient_material") and p_over["cost"] == 0)

        # 7) Revoke/undo check on forked snapshot (opened without stealing main lock)
        st_snap = MaterialWorldStore(home)
        st_snap.db_path = snap_before_mod
        st_snap.open_db_existing()
        try:
            snap_state = st_snap.load_state()
            checks["revoke_snapshot_preserves_m1_disc"] = (snap_state["objects"]["m1"]["shape"] == "disc" and snap_state["material_remaining"] == 4)
        finally:
            st_snap.close()

        checks["unowned_close_preserved_owner_lock"] = store.lock_path.exists()

        # 8) Simulated crash in-flight + reopen: call budget must stay deducted, failure_halted=True,
        #    and repeated pre_deduct_call MUST fail inside the transaction without double charging!
        cb_before_crash, cb_after_crash = store.pre_deduct_call(tick_at=3, next_decode_seq=4)
        store.close()
        reopened = MaterialWorldStore(home)
        reopened.acquire_lock()
        reopened.open_db_existing()
        try:
            r_state = reopened.load_state()
            double_blocked_same = False
            double_blocked_next = False
            try:
                reopened.pre_deduct_call(tick_at=3, next_decode_seq=4)
            except RuntimeError:
                double_blocked_same = True
            try:
                reopened.pre_deduct_call(tick_at=3, next_decode_seq=5)
            except RuntimeError:
                double_blocked_next = True
            # Contending store failing acquire_lock + close MUST NOT delete reopened's lock!
            intruder = MaterialWorldStore(home)
            lock_denied = False
            try:
                intruder.acquire_lock()
            except RuntimeError:
                lock_denied = True
            intruder.close()
            r_state_after = reopened.load_state()
            checks["crash_restart_no_double_charge_and_halted"] = (
                r_state["call_budget_remaining"] == cb_after_crash == cb_before_crash - 1
                and r_state["call_in_flight"] is True
                and r_state["failure_halted"] is True
                and r_state["material_remaining"] == 2
                and double_blocked_same
                and double_blocked_next
                and r_state_after["call_budget_remaining"] == cb_after_crash
            )
            checks["intruder_close_preserves_lock"] = lock_denied and reopened.lock_path.exists()
            status_ro = read_world_status_readonly(home)
            checks["readonly_status_ledger_consistent"] = (
                status_ro["call_budget_ledger_sum"] == status_ro["call_budget_remaining"]
                and status_ro["resumable"] is False
            )
        finally:
            reopened.close()
    except Exception:
        store.close()
        raise

    return {
        "column": "non_model_deterministic_fixture",
        "home_dir": str(home),
        "all_checks_ok": all(checks.values()),
        "checks": checks,
        "receipts": receipts,
        "public_speech_note": "这一版没有公开表达机会",
    }
