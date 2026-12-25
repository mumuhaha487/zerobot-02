"""Persistent SQLite material space with neutral physical occlusion and strict RFC-7396 delta validation.

Safety guarantees:
- All mutations live strictly inside the isolated SQLite world DB.
- Generated text can NEVER specify file paths, commands, SQL, URLs, HTML, or executable code.
- Data port accepts ONLY one complete, un-truncated, duplicate-key-free JSON object matching
  the exact restricted RFC-7396 merge-patch subset. Zero regex extraction, zero code-fence
  stripping, zero last-line fallback, zero auto-repair.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any

import numpy as np

SCHEMA_VERSION = 1
GRID_SIZE = 6
OCCLUSION_WIDTH = 2
MAX_OBJECTS = 12
KEY_RE = re.compile(r"^[a-z0-9_]{1,16}$")

SHAPES = ("block", "disc", "rod", "ring", "sheet", "wedge")
MATERIALS = ("clay", "wood", "stone", "glass", "iron", "cloth")

CREATE_COST = 2
MODIFY_COST = 1
DELETE_COST = 1
DEFAULT_INITIAL_MATERIAL = 16
DEFAULT_INITIAL_CALL_BUDGET = 12

DEFAULT_INITIAL_OBJECTS: dict[str, dict[str, Any]] = {
    "s1": {"x": 1, "y": 1, "shape": "block", "material": "stone"},
    "s2": {"x": 4, "y": 2, "shape": "rod", "material": "wood"},
}

ALLOWED_TOP_KEYS = frozenset({"base_version", "objects"})
ALLOWED_OBJ_KEYS = frozenset({"x", "y", "shape", "material"})


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def occluded_columns(tick: int) -> tuple[int, int]:
    """Neutral physical occlusion band sweeping across columns 0..5 independent of content."""
    start = int(tick) % GRID_SIZE
    return (start, (start + 1) % GRID_SIZE)


def is_occluded(x: int, tick: int) -> bool:
    return int(x) in occluded_columns(tick)


def split_visible_occluded(objects_full: dict[str, dict[str, Any]], tick: int) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    vis: dict[str, dict[str, Any]] = {}
    occ: dict[str, dict[str, Any]] = {}
    for k in sorted(objects_full.keys()):
        item = objects_full[k]
        if is_occluded(int(item["x"]), tick):
            occ[k] = copy.deepcopy(item)
        else:
            vis[k] = copy.deepcopy(item)
    return vis, occ


class _DuplicateKeyError(ValueError):
    pass


def _no_dup_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise _DuplicateKeyError(f"duplicate_key:{k}")
        out[k] = v
    return out


def validate_and_plan_patch(
    raw_output: str | None,
    *,
    finish_reason: str,
    current_objects: dict[str, dict[str, Any]],
    current_version: int,
    material_remaining: int,
) -> dict[str, Any]:
    """Strictly validate a restricted RFC-7396 merge patch against current state.

    Returns dict with keys:
      accepted (bool), status (str), reason (str), cost (int),
      next_objects (dict), changed_keys (list[str]), ops (list[dict])
    """
    base_fail = lambda status, reason: {
        "accepted": False,
        "status": status,
        "reason": reason,
        "cost": 0,
        "next_objects": copy.deepcopy(current_objects),
        "changed_keys": [],
        "ops": [],
    }
    if raw_output is None or raw_output == "":
        return base_fail("called_empty", "empty_output")
    if finish_reason == "length":
        return base_fail("called_rejected_patch", "truncated_finish_length")
    if "```" in raw_output:
        return base_fail("called_rejected_patch", "code_fence_forbidden")
    s = raw_output.strip()
    if not s:
        return base_fail("called_empty", "whitespace_only")
    if not (s.startswith("{") and s.endswith("}")):
        # Plain prose or mixed prose+JSON stays strictly private!
        if "{" in s or "}" in s:
            return base_fail("called_rejected_patch", "mixed_prose_or_unclean_wrapper")
        return base_fail("called_private_prose_only", "private_prose_no_patch")

    try:
        parsed = json.loads(s, object_pairs_hook=_no_dup_pairs_hook)
    except _DuplicateKeyError as exc:
        return base_fail("called_rejected_patch", str(exc))
    except Exception:
        return base_fail("called_rejected_patch", "invalid_json")

    if not isinstance(parsed, dict):
        return base_fail("called_rejected_patch", "top_level_not_object")
    if set(parsed.keys()) - ALLOWED_TOP_KEYS:
        return base_fail("called_rejected_patch", f"unknown_top_keys:{sorted(set(parsed.keys()) - ALLOWED_TOP_KEYS)}")
    if "base_version" not in parsed or "objects" not in parsed:
        return base_fail("called_rejected_patch", "missing_required_top_keys")
    bv = parsed["base_version"]
    if type(bv) is not int:
        return base_fail("called_rejected_patch", "base_version_not_int")
    if bv != int(current_version):
        return base_fail("called_rejected_patch", f"stale_version:{bv}!={current_version}")
    objs_patch = parsed["objects"]
    if not isinstance(objs_patch, dict):
        return base_fail("called_rejected_patch", "objects_not_dict")
    if not objs_patch:
        return base_fail("called_noop_patch", "empty_objects_patch")

    next_objs = copy.deepcopy(current_objects)
    ops: list[dict[str, Any]] = []
    cost = 0
    changed_keys: list[str] = []

    for k, v in sorted(objs_patch.items()):
        if not isinstance(k, str) or not KEY_RE.match(k):
            return base_fail("called_rejected_patch", f"invalid_object_key:{k}")
        if v is None:
            if k in next_objs:
                old = next_objs.pop(k)
                cost += DELETE_COST
                changed_keys.append(k)
                ops.append({"op": "delete", "key": k, "before": old, "after": None, "cost": DELETE_COST})
            else:
                ops.append({"op": "noop_delete_missing", "key": k, "before": None, "after": None, "cost": 0})
            continue
        if not isinstance(v, dict):
            return base_fail("called_rejected_patch", f"object_value_not_dict_or_null:{k}")
        extra_fields = set(v.keys()) - ALLOWED_OBJ_KEYS
        if extra_fields:
            return base_fail("called_rejected_patch", f"unknown_object_fields:{k}:{sorted(extra_fields)}")
        if not v:
            return base_fail("called_rejected_patch", f"empty_object_spec:{k}")
        for fk, fv in v.items():
            if fv is None:
                return base_fail("called_rejected_patch", f"null_field_forbidden:{k}.{fk}")
            if fk in ("x", "y"):
                if type(fv) is not int or not (0 <= fv < GRID_SIZE):
                    return base_fail("called_rejected_patch", f"coord_out_of_bounds:{k}.{fk}={fv}")
            elif fk == "shape":
                if not isinstance(fv, str) or fv not in SHAPES:
                    return base_fail("called_rejected_patch", f"invalid_shape:{k}={fv}")
            elif fk == "material":
                if not isinstance(fv, str) or fv not in MATERIALS:
                    return base_fail("called_rejected_patch", f"invalid_material:{k}={fv}")

        if k not in next_objs:
            if set(v.keys()) != ALLOWED_OBJ_KEYS:
                return base_fail("called_rejected_patch", f"create_missing_fields:{k}")
            new_obj = {"x": v["x"], "y": v["y"], "shape": v["shape"], "material": v["material"]}
            next_objs[k] = new_obj
            cost += CREATE_COST
            changed_keys.append(k)
            ops.append({"op": "create", "key": k, "before": None, "after": new_obj, "cost": CREATE_COST})
        else:
            old = next_objs[k]
            merged = {
                "x": v.get("x", old["x"]),
                "y": v.get("y", old["y"]),
                "shape": v.get("shape", old["shape"]),
                "material": v.get("material", old["material"]),
            }
            if merged == old:
                ops.append({"op": "noop_same_value", "key": k, "before": old, "after": merged, "cost": 0})
            else:
                next_objs[k] = merged
                cost += MODIFY_COST
                changed_keys.append(k)
                ops.append({"op": "modify", "key": k, "before": old, "after": merged, "cost": MODIFY_COST})

    if not changed_keys:
        return base_fail("called_noop_patch", "zero_effective_diff")
    if len(next_objs) > MAX_OBJECTS:
        return base_fail("called_rejected_patch", f"object_limit_exceeded:{len(next_objs)}>{MAX_OBJECTS}")
    seen_coords: dict[tuple[int, int], str] = {}
    for k in sorted(next_objs.keys()):
        c = (int(next_objs[k]["x"]), int(next_objs[k]["y"]))
        if c in seen_coords:
            return base_fail("called_rejected_patch", f"position_occupied:{c}:{seen_coords[c]}_and_{k}")
        seen_coords[c] = k
    if cost > int(material_remaining):
        return base_fail("called_rejected_patch", f"insufficient_material:need={cost}>have={material_remaining}")

    return {
        "accepted": True,
        "status": "called_mutated_world",
        "reason": "ok",
        "cost": cost,
        "next_objects": next_objs,
        "changed_keys": changed_keys,
        "ops": ops,
    }


def _pack_npz_bytes(arrays: dict[str, np.ndarray]) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def _unpack_npz_bytes(raw: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


class MaterialWorldStore:
    """Single-writer atomic SQLite store for an isolated material-space individual."""

    def __init__(self, home_dir: str | Path) -> None:
        self.home_dir = Path(home_dir).expanduser().resolve()
        self.db_path = self.home_dir / "world.sqlite3"
        self.lock_path = self.home_dir / "world.lock"
        self._lock_fd: int | None = None
        self.conn: sqlite3.Connection | None = None

    def exists_db(self) -> bool:
        return self.db_path.is_file() and self.db_path.stat().st_size > 0

    def acquire_lock(self) -> None:
        self.home_dir.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"pid={os.getpid()} utc={utc_now()}".encode("ascii"))
            self._lock_fd = fd
        except FileExistsError:
            raise RuntimeError(f"存档已被锁定或上次异常未释放锁：{self.lock_path}")

    def release_lock(self) -> None:
        if self._lock_fd is not None:
            try:
                os.close(self._lock_fd)
            finally:
                self._lock_fd = None
        if self.lock_path.exists():
            try:
                self.lock_path.unlink()
            except OSError:
                pass

    def open_db(self) -> None:
        self.conn = sqlite3.connect(str(self.db_path), isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=FULL")
        self._ensure_schema()

    def close(self) -> None:
        if self.conn is not None:
            try:
                self.conn.close()
            finally:
                self.conn = None
        self.release_lock()

    def _ensure_schema(self) -> None:
        assert self.conn is not None
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value_text TEXT,
                value_blob BLOB
            );
            CREATE TABLE IF NOT EXISTS objects (
                obj_key TEXT PRIMARY KEY,
                x INTEGER NOT NULL,
                y INTEGER NOT NULL,
                shape TEXT NOT NULL,
                material TEXT NOT NULL,
                created_tick INTEGER NOT NULL,
                updated_tick INTEGER NOT NULL,
                origin TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS call_ledger (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                utc TEXT NOT NULL,
                tick_at INTEGER NOT NULL,
                delta INTEGER NOT NULL,
                reason TEXT NOT NULL,
                balance_after INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS ticks (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                utc TEXT NOT NULL,
                tick_before INTEGER NOT NULL,
                tick_after INTEGER NOT NULL,
                version_before INTEGER NOT NULL,
                version_after INTEGER NOT NULL,
                status TEXT NOT NULL,
                reason TEXT NOT NULL,
                trigger_source TEXT NOT NULL,
                perception_text TEXT NOT NULL,
                visible_json TEXT NOT NULL,
                occluded_json TEXT NOT NULL,
                world_before_json TEXT NOT NULL,
                world_after_json TEXT NOT NULL,
                raw_output_text TEXT,
                input_token_ids_json TEXT,
                output_token_ids_json TEXT,
                finish_reason TEXT,
                material_before INTEGER NOT NULL,
                material_after INTEGER NOT NULL,
                material_spent INTEGER NOT NULL,
                call_budget_before INTEGER NOT NULL,
                call_budget_after INTEGER NOT NULL,
                ops_json TEXT,
                meta_json TEXT
            );
            """
        )

    def _set_meta(self, key: str, value_text: str | None = None, value_blob: bytes | None = None) -> None:
        assert self.conn is not None
        self.conn.execute(
            "INSERT INTO meta(key, value_text, value_blob) VALUES(?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value_text=excluded.value_text, value_blob=excluded.value_blob",
            (key, value_text, value_blob),
        )

    def init_new(
        self,
        *,
        run_id: str,
        backend_kind: str,
        is_formal: bool,
        identity: dict[str, Any],
        config: dict[str, Any],
        initial_objects: dict[str, dict[str, Any]] | None = None,
        initial_material: int = DEFAULT_INITIAL_MATERIAL,
        initial_call_budget: int = DEFAULT_INITIAL_CALL_BUDGET,
        snn_arrays: dict[str, np.ndarray] | None = None,
        assoc_arrays: dict[str, np.ndarray] | None = None,
        rng_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.conn is None:
            self.acquire_lock()
            self.open_db()
        assert self.conn is not None
        if self.conn.execute("SELECT COUNT(*) FROM meta").fetchone()[0] > 0:
            raise RuntimeError(f"拒绝重置已存在的世界数据库：{self.db_path}")

        objs = DEFAULT_INITIAL_OBJECTS if initial_objects is None else initial_objects
        id_sha = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        cfg_sha = hashlib.sha256(json.dumps(config, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        now = utc_now()

        self.conn.execute("BEGIN IMMEDIATE")
        try:
            self._set_meta("schema_version", str(SCHEMA_VERSION))
            self._set_meta("run_id", run_id)
            self._set_meta("backend_kind", backend_kind)
            self._set_meta("is_formal", "1" if is_formal else "0")
            self._set_meta("identity_json", json.dumps(identity, ensure_ascii=False, sort_keys=True))
            self._set_meta("identity_sha256", id_sha)
            self._set_meta("config_json", json.dumps(config, ensure_ascii=False, sort_keys=True))
            self._set_meta("config_sha256", cfg_sha)
            self._set_meta("tick", "0")
            self._set_meta("world_version", "1")
            self._set_meta("material_initial", str(int(initial_material)))
            self._set_meta("material_remaining", str(int(initial_material)))
            self._set_meta("call_budget_initial", str(int(initial_call_budget)))
            self._set_meta("call_budget_remaining", str(int(initial_call_budget)))
            self._set_meta("next_decode_seq", "0")
            self._set_meta("call_in_flight", "0")
            self._set_meta("failure_halted", "0")
            self._set_meta("created_utc", now)
            self._set_meta("updated_utc", now)
            if snn_arrays is not None:
                self._set_meta("snn_arrays_blob", value_blob=_pack_npz_bytes(snn_arrays))
            if assoc_arrays is not None:
                self._set_meta("assoc_arrays_blob", value_blob=_pack_npz_bytes(assoc_arrays))
            if rng_state is not None:
                self._set_meta("rng_state_json", json.dumps(rng_state))

            for k, v in sorted(objs.items()):
                self.conn.execute(
                    "INSERT INTO objects(obj_key, x, y, shape, material, created_tick, updated_tick, origin) "
                    "VALUES(?, ?, ?, ?, ?, 0, 0, 'initial_site')",
                    (k, int(v["x"]), int(v["y"]), str(v["shape"]), str(v["material"])),
                )
            self.conn.execute(
                "INSERT INTO call_ledger(utc, tick_at, delta, reason, balance_after) VALUES(?, 0, ?, 'initial_call_budget', ?)",
                (now, int(initial_call_budget), int(initial_call_budget)),
            )
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise
        return self.load_state()

    def load_state(self) -> dict[str, Any]:
        assert self.conn is not None
        rows = self.conn.execute("SELECT key, value_text, value_blob FROM meta").fetchall()
        if not rows:
            raise RuntimeError(f"空或不完整的世界数据库：{self.db_path}")
        meta = {r["key"]: r["value_text"] for r in rows if r["value_text"] is not None}
        blobs = {r["key"]: r["value_blob"] for r in rows if r["value_blob"] is not None}
        if meta.get("schema_version") != str(SCHEMA_VERSION):
            raise RuntimeError(f"不支持的数据库版本：{meta.get('schema_version')}")
        objs = {}
        for r in self.conn.execute("SELECT obj_key, x, y, shape, material FROM objects ORDER BY obj_key").fetchall():
            objs[r["obj_key"]] = {"x": int(r["x"]), "y": int(r["y"]), "shape": r["shape"], "material": r["material"]}
        return {
            "run_id": meta["run_id"],
            "backend_kind": meta["backend_kind"],
            "is_formal": meta["is_formal"] == "1",
            "identity_sha256": meta["identity_sha256"],
            "config_sha256": meta["config_sha256"],
            "tick": int(meta["tick"]),
            "world_version": int(meta["world_version"]),
            "material_initial": int(meta["material_initial"]),
            "material_remaining": int(meta["material_remaining"]),
            "call_budget_initial": int(meta["call_budget_initial"]),
            "call_budget_remaining": int(meta["call_budget_remaining"]),
            "next_decode_seq": int(meta["next_decode_seq"]),
            "call_in_flight": meta["call_in_flight"] == "1",
            "failure_halted": meta["failure_halted"] == "1",
            "objects": objs,
            "snn_arrays": _unpack_npz_bytes(blobs["snn_arrays_blob"]) if "snn_arrays_blob" in blobs else None,
            "assoc_arrays": _unpack_npz_bytes(blobs["assoc_arrays_blob"]) if "assoc_arrays_blob" in blobs else None,
            "rng_state": json.loads(meta["rng_state_json"]) if "rng_state_json" in meta else None,
            "updated_utc": meta["updated_utc"],
        }

    def pre_deduct_call(self, *, tick_at: int, next_decode_seq: int) -> tuple[int, int]:
        """Atomically deduct 1 call budget & mark in-flight BEFORE calling model."""
        assert self.conn is not None
        now = utc_now()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            rem = int(self.conn.execute("SELECT value_text FROM meta WHERE key='call_budget_remaining'").fetchone()[0])
            if rem <= 0:
                raise RuntimeError("call_budget_exhausted")
            new_rem = rem - 1
            self._set_meta("call_budget_remaining", str(new_rem))
            self._set_meta("next_decode_seq", str(int(next_decode_seq)))
            self._set_meta("call_in_flight", "1")
            self._set_meta("failure_halted", "1")
            self._set_meta("updated_utc", now)
            self.conn.execute(
                "INSERT INTO call_ledger(utc, tick_at, delta, reason, balance_after) VALUES(?, ?, -1, ?, ?)",
                (now, int(tick_at), f"pre_deduct_tick_{int(tick_at)}", new_rem),
            )
            self.conn.execute("COMMIT")
            return rem, new_rem
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def commit_tick_step(
        self,
        *,
        tick_before: int,
        tick_after: int,
        version_before: int,
        version_after: int,
        status: str,
        reason: str,
        trigger_source: str,
        perception_text: str,
        visible_objs: dict[str, dict[str, Any]],
        occluded_objs: dict[str, dict[str, Any]],
        world_before: dict[str, dict[str, Any]],
        world_after: dict[str, dict[str, Any]],
        raw_output_text: str | None,
        input_token_ids: list[int] | None,
        output_token_ids: list[int] | None,
        finish_reason: str | None,
        material_before: int,
        material_after: int,
        material_spent: int,
        call_budget_before: int,
        call_budget_after: int,
        ops: list[dict[str, Any]] | None,
        meta_extra: dict[str, Any] | None,
        snn_arrays: dict[str, np.ndarray] | None,
        assoc_arrays: dict[str, np.ndarray] | None,
        rng_state: dict[str, Any] | None,
        clear_in_flight: bool = True,
        halt: bool = False,
        origin_tag: str = "model_patch",
    ) -> None:
        assert self.conn is not None
        now = utc_now()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            if world_after != world_before:
                existing = {
                    r["obj_key"]: (r["created_tick"], r["updated_tick"], r["origin"])
                    for r in self.conn.execute("SELECT obj_key, created_tick, updated_tick, origin FROM objects").fetchall()
                }
                self.conn.execute("DELETE FROM objects")
                for k, v in sorted(world_after.items()):
                    if k in existing and world_before.get(k) == v:
                        ctick, utick, orig = existing[k]
                    elif k in existing:
                        ctick, _old_u, _old_o = existing[k]
                        utick, orig = int(tick_after), origin_tag
                    else:
                        ctick, utick, orig = int(tick_after), int(tick_after), origin_tag
                    self.conn.execute(
                        "INSERT INTO objects(obj_key, x, y, shape, material, created_tick, updated_tick, origin) "
                        "VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
                        (k, int(v["x"]), int(v["y"]), str(v["shape"]), str(v["material"]), int(ctick), int(utick), orig),
                    )
            self._set_meta("tick", str(int(tick_after)))
            self._set_meta("world_version", str(int(version_after)))
            self._set_meta("material_remaining", str(int(material_after)))
            self._set_meta("updated_utc", now)
            if clear_in_flight:
                self._set_meta("call_in_flight", "0")
            self._set_meta("failure_halted", "1" if halt else "0")
            if snn_arrays is not None:
                self._set_meta("snn_arrays_blob", value_blob=_pack_npz_bytes(snn_arrays))
            if assoc_arrays is not None:
                self._set_meta("assoc_arrays_blob", value_blob=_pack_npz_bytes(assoc_arrays))
            if rng_state is not None:
                self._set_meta("rng_state_json", json.dumps(rng_state))

            self.conn.execute(
                """
                INSERT INTO ticks(
                    utc, tick_before, tick_after, version_before, version_after,
                    status, reason, trigger_source, perception_text,
                    visible_json, occluded_json, world_before_json, world_after_json,
                    raw_output_text, input_token_ids_json, output_token_ids_json, finish_reason,
                    material_before, material_after, material_spent,
                    call_budget_before, call_budget_after, ops_json, meta_json
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now, int(tick_before), int(tick_after), int(version_before), int(version_after),
                    status, reason, trigger_source, perception_text,
                    json.dumps(visible_objs, ensure_ascii=False, sort_keys=True),
                    json.dumps(occluded_objs, ensure_ascii=False, sort_keys=True),
                    json.dumps(world_before, ensure_ascii=False, sort_keys=True),
                    json.dumps(world_after, ensure_ascii=False, sort_keys=True),
                    raw_output_text,
                    json.dumps(input_token_ids or []),
                    json.dumps(output_token_ids or []),
                    finish_reason,
                    int(material_before), int(material_after), int(material_spent),
                    int(call_budget_before), int(call_budget_after),
                    json.dumps(ops or [], ensure_ascii=False),
                    json.dumps(meta_extra or {}, ensure_ascii=False),
                ),
            )
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def backup_to(self, dst_db_path: str | Path) -> Path:
        assert self.conn is not None
        dst = Path(dst_db_path).expanduser().resolve()
        dst.parent.mkdir(parents=True, exist_ok=True)
        dcon = sqlite3.connect(str(dst))
        self.conn.backup(dcon)
        dcon.close()
        return dst


def read_world_status_readonly(home_dir: str | Path) -> dict[str, Any]:
    db = Path(home_dir).expanduser().resolve() / "world.sqlite3"
    if not db.is_file():
        raise FileNotFoundError(f"未找到世界存档：{db}")
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    meta = {r["key"]: r["value_text"] for r in con.execute("SELECT key, value_text FROM meta WHERE value_text IS NOT NULL").fetchall()}
    objs = {
        r["obj_key"]: {"x": int(r["x"]), "y": int(r["y"]), "shape": r["shape"], "material": r["material"]}
        for r in con.execute("SELECT obj_key, x, y, shape, material FROM objects ORDER BY obj_key").fetchall()
    }
    tick = int(meta["tick"])
    vis, occ = split_visible_occluded(objs, tick)
    tick_rows = [dict(r) for r in con.execute("SELECT tick_after, status, reason, material_spent, call_budget_after FROM ticks ORDER BY seq DESC LIMIT 8").fetchall()]
    ledger_sum = int(con.execute("SELECT COALESCE(SUM(delta), 0) FROM call_ledger").fetchone()[0])
    total_ticks = int(con.execute("SELECT COUNT(*) FROM ticks").fetchone()[0])
    con.close()
    return {
        "run_id": meta["run_id"],
        "is_formal": meta["is_formal"] == "1",
        "backend_kind": meta["backend_kind"],
        "tick": tick,
        "world_version": int(meta["world_version"]),
        "occluded_columns": list(occluded_columns(tick)),
        "material_remaining": int(meta["material_remaining"]),
        "material_initial": int(meta["material_initial"]),
        "call_budget_remaining": int(meta["call_budget_remaining"]),
        "call_budget_ledger_sum": ledger_sum,
        "failure_halted": meta["failure_halted"] == "1",
        "call_in_flight": meta["call_in_flight"] == "1",
        "visible_objects": vis,
        "occluded_objects": occ,
        "ticks_logged": total_ticks,
        "recent_ticks": list(reversed(tick_rows)),
        "public_speech_channel": False,
        "public_speech_note": "这一版没有公开表达机会",
    }
