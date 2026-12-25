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
import secrets
import sqlite3
import time
from typing import Any

import numpy as np

SCHEMA_VERSION = 2
SUPPORTED_READONLY_SCHEMAS = frozenset({"1", "2"})
LINEAGE_MAINLINE = "mainline"
CF_BRANCH_NAMES = ("real_consequence", "cost_only_revoked", "same_cost_unrelated")
CF_LINEAGE_ROLES = frozenset(f"counterfactual_{b}" for b in CF_BRANCH_NAMES)
RNG_POLICY_DERIVED = "per_step_derived_seed_no_evolved_stream"
TRANSIENT_IDENTITY_KEYS = frozenset(
    {
        "load_elapsed_sec",
        "cuda_allocated_after_load_mb",
        "cuda_max_alloc_mb",
        "cuda_alloc_mb",
    }
)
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


def sha256_file_bytes(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_resume_identity(identity: dict[str, Any]) -> dict[str, Any]:
    """Strip ONLY transient load telemetry while preserving model/weight/protocol/device identity."""
    if not isinstance(identity, dict) or not identity:
        raise ValueError("identity must be a non-empty dict")
    return {k: copy.deepcopy(v) for k, v in identity.items() if k not in TRANSIENT_IDENTITY_KEYS}


def split_identity_telemetry(identity: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    canon = canonical_resume_identity(identity)
    telem = {k: copy.deepcopy(v) for k, v in identity.items() if k in TRANSIENT_IDENTITY_KEYS}
    return canon, telem


def canonical_sha256(obj: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def copy_sqlite_readonly(src_db_path: str | Path, dst_db_path: str | Path) -> Path:
    """Safely back up an external SQLite DB opened strictly read-only (never touches locks or source)."""
    src = Path(src_db_path).expanduser().resolve()
    dst = Path(dst_db_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"未找到源数据库：{src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    scon = sqlite3.connect(f"file:{src.as_posix()}?mode=ro", uri=True)
    try:
        dcon = sqlite3.connect(str(dst))
        try:
            scon.backup(dcon)
        finally:
            dcon.close()
    finally:
        scon.close()
    return dst


def build_same_cost_unrelated_world(
    *,
    world_before: dict[str, dict[str, Any]],
    world_real_after: dict[str, dict[str, Any]],
    real_changed_keys: list[str] | set[str],
    target_cost: int,
) -> dict[str, Any]:
    """Construct a strict same-cost unrelated external world outcome from world_before.

    Enforces ALL invariants:
    - Exact cost match (`create=2`, `modify=1`).
    - Disjoint object keys from real_changed_keys / actual diff keys.
    - Never overwrites an existing key in world_before or world_real_after.
    - Zero coordinate collisions (created coords avoid both world_before and world_real_after).
    - Distinct from both world_before and world_real_after.
    Returns `available=False` with explicit reason if no valid unrelated outcome exists.
    """
    cost = int(target_cost)
    if cost <= 0:
        return {"available": False, "reason": f"non_positive_cost:{cost}", "cost": 0, "objects": None, "ops": []}

    real_keys = set(real_changed_keys) | {
        k
        for k in set(world_before.keys()) | set(world_real_after.keys())
        if world_before.get(k) != world_real_after.get(k)
    }
    alt_existing = [k for k in sorted(world_before.keys()) if k not in real_keys]
    forbidden_keys = set(world_before.keys()) | set(world_real_after.keys()) | real_keys
    forbidden_coords = {
        (int(v["x"]), int(v["y"])) for v in world_before.values()
    } | {
        (int(v["x"]), int(v["y"])) for v in world_real_after.values()
    }
    free_coords = [
        (x, y)
        for x in range(GRID_SIZE)
        for y in range(GRID_SIZE)
        if (x, y) not in forbidden_coords
    ]
    max_create = min(cost // CREATE_COST, len(free_coords), max(0, MAX_OBJECTS - len(world_before)))

    chosen: tuple[int, int] | None = None
    for n_create in range(max_create, -1, -1):
        rem = cost - n_create * CREATE_COST
        if rem % MODIFY_COST != 0:
            continue
        n_modify = rem // MODIFY_COST
        if n_modify <= len(alt_existing):
            chosen = (n_create, n_modify)
            break

    if chosen is None:
        return {
            "available": False,
            "reason": (
                f"cannot_construct_unrelated_cost_{cost}"
                f":free_coords={len(free_coords)},alt_existing={len(alt_existing)},objs={len(world_before)}"
            ),
            "cost": 0,
            "objects": None,
            "ops": [],
        }

    n_create, n_modify = chosen
    next_objs = copy.deepcopy(world_before)
    ops: list[dict[str, Any]] = []
    touched_keys: set[str] = set()
    used_keys = set(forbidden_keys)
    total_cost = 0

    seq = 1
    for i in range(n_create):
        while f"u{seq}" in used_keys:
            seq += 1
        new_key = f"u{seq}"
        if not KEY_RE.match(new_key):
            return {"available": False, "reason": f"fresh_key_invalid:{new_key}", "cost": 0, "objects": None, "ops": []}
        used_keys.add(new_key)
        fx, fy = free_coords[i]
        shape = "sheet" if i == 0 else SHAPES[i % len(SHAPES)]
        material = "cloth" if i == 0 else MATERIALS[i % len(MATERIALS)]
        new_obj = {"x": fx, "y": fy, "shape": shape, "material": material}
        next_objs[new_key] = new_obj
        touched_keys.add(new_key)
        total_cost += CREATE_COST
        ops.append({"op": "create", "key": new_key, "before": None, "after": new_obj, "cost": CREATE_COST})

    for j in range(n_modify):
        k = alt_existing[j]
        old = next_objs[k]
        new_mat = next((m for m in MATERIALS if m != old["material"]), None)
        if new_mat is None:
            return {"available": False, "reason": f"no_distinct_material:{k}", "cost": 0, "objects": None, "ops": []}
        after = {**old, "material": new_mat}
        next_objs[k] = after
        touched_keys.add(k)
        total_cost += MODIFY_COST
        ops.append({"op": "modify", "key": k, "before": old, "after": after, "cost": MODIFY_COST})

    # Explicit invariant verification before returning.
    if total_cost != cost:
        return {"available": False, "reason": f"cost_mismatch:{total_cost}!={cost}", "cost": 0, "objects": None, "ops": []}
    if not touched_keys.isdisjoint(real_keys):
        return {"available": False, "reason": "touched_key_overlaps_real", "cost": 0, "objects": None, "ops": []}
    if len(next_objs) > MAX_OBJECTS:
        return {"available": False, "reason": "object_limit_exceeded", "cost": 0, "objects": None, "ops": []}
    if next_objs == world_before or next_objs == world_real_after:
        return {"available": False, "reason": "equivalent_to_before_or_real", "cost": 0, "objects": None, "ops": []}
    seen_coords: set[tuple[int, int]] = set()
    for v in next_objs.values():
        c = (int(v["x"]), int(v["y"]))
        if not (0 <= c[0] < GRID_SIZE and 0 <= c[1] < GRID_SIZE) or c in seen_coords:
            return {"available": False, "reason": f"coord_invalid_or_collision:{c}", "cost": 0, "objects": None, "ops": []}
        seen_coords.add(c)

    return {
        "available": True,
        "reason": "ok",
        "cost": total_cost,
        "objects": next_objs,
        "touched_keys": sorted(touched_keys),
        "ops": ops,
    }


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
        self._owns_lock: bool = False
        self._lock_token: str | None = None
        self.conn: sqlite3.Connection | None = None

    def exists_db(self) -> bool:
        return self.db_path.is_file() and self.db_path.stat().st_size > 0

    def acquire_lock(self) -> None:
        if self._owns_lock:
            raise RuntimeError(f"当前句柄已持有写锁：{self.lock_path}")
        self.home_dir.mkdir(parents=True, exist_ok=True)
        token = secrets.token_hex(16)
        try:
            fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise RuntimeError(f"存档已被锁定或上次异常未释放锁：{self.lock_path}")
        try:
            os.write(fd, f"token={token} pid={os.getpid()} utc={utc_now()}".encode("ascii"))
            self._lock_fd = fd
            self._lock_token = token
            self._owns_lock = True
        except Exception:
            os.close(fd)
            try:
                self.lock_path.unlink()
            except OSError:
                pass
            raise

    def release_lock(self) -> None:
        if not self._owns_lock:
            return
        token = self._lock_token
        if self._lock_fd is not None:
            try:
                os.close(self._lock_fd)
            finally:
                self._lock_fd = None
        self._owns_lock = False
        self._lock_token = None
        if token and self.lock_path.exists():
            try:
                raw = self.lock_path.read_text(encoding="ascii", errors="ignore")
                if f"token={token}" in raw:
                    self.lock_path.unlink()
            except OSError:
                pass

    def open_db(self) -> None:
        self.conn = sqlite3.connect(str(self.db_path), isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=FULL")
        self._ensure_schema()

    def open_db_existing(self) -> None:
        """Open an existing schema-v2 DB strictly without creating tables or resetting empty/legacy DBs."""
        if not self.exists_db():
            raise FileNotFoundError(f"未找到有效世界数据库：{self.db_path}")
        con = sqlite3.connect(str(self.db_path), isolation_level=None)
        con.row_factory = sqlite3.Row
        try:
            chk = con.execute("PRAGMA integrity_check").fetchone()[0]
            if chk != "ok":
                raise RuntimeError(f"数据库完整性检查失败：{chk}")
            tables = {
                r[0]
                for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            required = {"meta", "objects", "call_ledger", "ticks", "interventions"}
            meta_row = (
                con.execute("SELECT value_text FROM meta WHERE key='schema_version'").fetchone()
                if "meta" in tables
                else None
            )
            sv = None if meta_row is None else meta_row[0]
            if sv != str(SCHEMA_VERSION):
                raise RuntimeError(f"拒绝打开旧版或不支持的数据库版本：{sv}（要求 {SCHEMA_VERSION}）")
            missing = required - tables
            if missing:
                raise RuntimeError(f"数据库缺少必要数据表：{sorted(missing)}")
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=FULL")
        except Exception:
            con.close()
            raise
        self.conn = con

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
            CREATE TABLE IF NOT EXISTS interventions (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                utc TEXT NOT NULL,
                at_tick INTEGER NOT NULL,
                branch TEXT NOT NULL,
                reason TEXT NOT NULL,
                before_json TEXT NOT NULL,
                after_json TEXT NOT NULL,
                details_json TEXT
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
        protocol_sha256: str = "",
        shared_maps_sha256: str = "",
        rng_policy: str = RNG_POLICY_DERIVED,
        initial_objects: dict[str, dict[str, Any]] | None = None,
        initial_material: int = DEFAULT_INITIAL_MATERIAL,
        initial_call_budget: int = DEFAULT_INITIAL_CALL_BUDGET,
        snn_arrays: dict[str, np.ndarray] | None = None,
        assoc_arrays: dict[str, np.ndarray] | None = None,
        rng_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if int(initial_material) < 0 or int(initial_call_budget) < 0:
            raise ValueError("initial_material 和 initial_call_budget 不能为负数")
        canon_id, telem_id = split_identity_telemetry(identity)
        if not isinstance(config, dict):
            raise ValueError("config must be a dict")
        if self.conn is None:
            if self.db_path.exists():
                raise RuntimeError(f"拒绝覆盖或重置已存在的世界数据库：{self.db_path}")
            self.acquire_lock()
            try:
                self.open_db()
            except Exception:
                self.close()
                raise
        assert self.conn is not None
        if self.conn.execute("SELECT COUNT(*) FROM meta").fetchone()[0] > 0:
            raise RuntimeError(f"拒绝重置已存在的世界数据库：{self.db_path}")

        objs = DEFAULT_INITIAL_OBJECTS if initial_objects is None else initial_objects
        id_sha = canonical_sha256(canon_id)
        cfg_sha = canonical_sha256(config)
        now = utc_now()

        self.conn.execute("BEGIN IMMEDIATE")
        try:
            self._set_meta("schema_version", str(SCHEMA_VERSION))
            self._set_meta("run_id", run_id)
            self._set_meta("lineage_role", LINEAGE_MAINLINE)
            self._set_meta("parent_run_id", "")
            self._set_meta("branch_id", "")
            self._set_meta("branch_origin", "")
            self._set_meta("backend_kind", backend_kind)
            self._set_meta("is_formal", "1" if is_formal else "0")
            self._set_meta("identity_json", json.dumps(canon_id, ensure_ascii=False, sort_keys=True))
            self._set_meta("identity_sha256", id_sha)
            self._set_meta("identity_telemetry_json", json.dumps(telem_id, ensure_ascii=False, sort_keys=True))
            self._set_meta("config_json", json.dumps(config, ensure_ascii=False, sort_keys=True))
            self._set_meta("config_sha256", cfg_sha)
            self._set_meta("protocol_sha256", str(protocol_sha256))
            self._set_meta("shared_maps_sha256", str(shared_maps_sha256))
            self._set_meta("rng_policy", str(rng_policy))
            self._set_meta("tick", "0")
            self._set_meta("world_version", "1")
            self._set_meta("material_initial", str(int(initial_material)))
            self._set_meta("material_remaining", str(int(initial_material)))
            self._set_meta("call_budget_initial", str(int(initial_call_budget)))
            self._set_meta("call_budget_remaining", str(int(initial_call_budget)))
            self._set_meta("next_decode_seq", "0")
            self._set_meta("call_in_flight", "0")
            self._set_meta("failure_halted", "0")
            self._set_meta("first_valid_mutation_seen", "0")
            self._set_meta("first_valid_mutation_json", "")
            self._set_meta("first_valid_mutation_cut_file", "")
            self._set_meta("created_utc", now)
            self._set_meta("updated_utc", now)
            if snn_arrays is not None:
                self._set_meta("snn_arrays_blob", value_blob=_pack_npz_bytes(snn_arrays))
            if assoc_arrays is not None:
                self._set_meta("assoc_arrays_blob", value_blob=_pack_npz_bytes(assoc_arrays))
            if rng_state is not None:
                self._set_meta("rng_state_json", json.dumps(rng_state, ensure_ascii=False, sort_keys=True))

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
            raise RuntimeError(f"不支持的数据库版本：{meta.get('schema_version')}（要求 {SCHEMA_VERSION}）")
        objs = {}
        for r in self.conn.execute("SELECT obj_key, x, y, shape, material FROM objects ORDER BY obj_key").fetchall():
            objs[r["obj_key"]] = {"x": int(r["x"]), "y": int(r["y"]), "shape": r["shape"], "material": r["material"]}
        ledger_sum = int(self.conn.execute("SELECT COALESCE(SUM(delta), 0) FROM call_ledger").fetchone()[0])
        interventions_cnt = int(self.conn.execute("SELECT COUNT(*) FROM interventions").fetchone()[0])
        fvm_raw = meta.get("first_valid_mutation_json", "")
        return {
            "schema_version": int(meta["schema_version"]),
            "run_id": meta["run_id"],
            "lineage_role": meta.get("lineage_role") or None,
            "parent_run_id": meta.get("parent_run_id", ""),
            "branch_id": meta.get("branch_id", ""),
            "branch_origin": meta.get("branch_origin", ""),
            "backend_kind": meta["backend_kind"],
            "is_formal": meta["is_formal"] == "1",
            "identity": json.loads(meta["identity_json"]),
            "identity_sha256": meta["identity_sha256"],
            "identity_telemetry": json.loads(meta["identity_telemetry_json"]) if meta.get("identity_telemetry_json") else {},
            "config": json.loads(meta["config_json"]),
            "config_sha256": meta["config_sha256"],
            "protocol_sha256": meta.get("protocol_sha256", ""),
            "shared_maps_sha256": meta.get("shared_maps_sha256", ""),
            "rng_policy": meta.get("rng_policy", RNG_POLICY_DERIVED),
            "tick": int(meta["tick"]),
            "world_version": int(meta["world_version"]),
            "material_initial": int(meta["material_initial"]),
            "material_remaining": int(meta["material_remaining"]),
            "call_budget_initial": int(meta["call_budget_initial"]),
            "call_budget_remaining": int(meta["call_budget_remaining"]),
            "call_budget_ledger_sum": ledger_sum,
            "next_decode_seq": int(meta["next_decode_seq"]),
            "call_in_flight": meta["call_in_flight"] == "1",
            "failure_halted": meta["failure_halted"] == "1",
            "first_valid_mutation_seen": meta.get("first_valid_mutation_seen") == "1",
            "first_valid_mutation": json.loads(fvm_raw) if fvm_raw else None,
            "first_valid_mutation_cut_file": meta.get("first_valid_mutation_cut_file") or None,
            "interventions_count": interventions_cnt,
            "objects": objs,
            "snn_arrays": _unpack_npz_bytes(blobs["snn_arrays_blob"]) if "snn_arrays_blob" in blobs else None,
            "assoc_arrays": _unpack_npz_bytes(blobs["assoc_arrays_blob"]) if "assoc_arrays_blob" in blobs else None,
            "rng_state": json.loads(meta["rng_state_json"]) if meta.get("rng_state_json") else None,
            "updated_utc": meta["updated_utc"],
        }

    def _validate_common_resume_state(
        self,
        st: dict[str, Any],
        *,
        expected_backend_kind: str,
        expected_is_formal: bool,
        expected_identity: dict[str, Any],
        expected_config: dict[str, Any],
        expected_protocol_sha256: str,
        expected_shared_maps_sha256: str,
        require_neural_state: bool,
    ) -> None:
        exp_id_sha = canonical_sha256(canonical_resume_identity(expected_identity))
        exp_cfg_sha = canonical_sha256(expected_config)

        if st["backend_kind"] != str(expected_backend_kind):
            raise RuntimeError(f"后端类型不符：{st['backend_kind']} != {expected_backend_kind}")
        if st["is_formal"] != bool(expected_is_formal):
            raise RuntimeError(f"正式/开发身份不符：{st['is_formal']} != {bool(expected_is_formal)}")
        if st["identity_sha256"] != exp_id_sha:
            raise RuntimeError("模型身份、权重摘要、量化/设备或运行环境与存档不符，拒绝恢复")
        if st["config_sha256"] != exp_cfg_sha:
            raise RuntimeError("配置摘要（种子、参数、规则或协议）与存档不符，拒绝恢复")
        if st["protocol_sha256"] != str(expected_protocol_sha256):
            raise RuntimeError("协议摘要与存档不符，拒绝恢复")
        if st["shared_maps_sha256"] != str(expected_shared_maps_sha256):
            raise RuntimeError("共享投影摘要与存档不符，拒绝恢复")
        if st["call_in_flight"]:
            raise RuntimeError("存档存在未完成调用（call_in_flight=1），拒绝恢复或重播，已保全账本")
        if st["failure_halted"]:
            raise RuntimeError("存档处于停呼状态（failure_halted=1），拒绝恢复，已保全账本")
        if st["call_budget_ledger_sum"] != st["call_budget_remaining"]:
            raise RuntimeError(
                f"调用账本不一致：ledger_sum={st['call_budget_ledger_sum']} != balance={st['call_budget_remaining']}"
            )
        if require_neural_state and (st["snn_arrays"] is None or st["assoc_arrays"] is None):
            raise RuntimeError("存档缺少 SNN 或关联记忆状态，拒绝恢复为神经个体")
        assert self.conn is not None
        max_tick_row = self.conn.execute("SELECT MAX(tick_after) FROM ticks").fetchone()[0]
        if max_tick_row is None:
            if st["tick"] != 0:
                raise RuntimeError(f"空 ticks 表但 tick={st['tick']}，拒绝恢复")
        elif int(max_tick_row) != st["tick"]:
            raise RuntimeError(f"ticks 进度与 meta 不符：{max_tick_row} != {st['tick']}")
        deduct_cnt = int(self.conn.execute("SELECT COUNT(*) FROM call_ledger WHERE delta = -1").fetchone()[0])
        if deduct_cnt != st["next_decode_seq"]:
            raise RuntimeError(f"解码序号与账本扣费次数不符：next_decode_seq={st['next_decode_seq']} != {deduct_cnt}")

    def open_for_resume(
        self,
        *,
        expected_backend_kind: str,
        expected_is_formal: bool,
        expected_identity: dict[str, Any],
        expected_config: dict[str, Any],
        expected_protocol_sha256: str = "",
        expected_shared_maps_sha256: str = "",
        require_neural_state: bool = True,
    ) -> dict[str, Any]:
        """Acquire exclusive lock and strictly validate a clean MAINLINE schema-v2 archive for explicit resume.

        Refuses legacy v1 DBs, unstamped lineage DBs, ALL counterfactual branches (including
        un-intervened `real_consequence` copies regardless of path/name), and any DB with interventions.
        """
        if not self.exists_db():
            raise FileNotFoundError(f"未找到可恢复的世界存档（拒绝新建重置）：{self.db_path}")
        self.acquire_lock()
        try:
            self.open_db_existing()
            st = self.load_state()
            role = st["lineage_role"]
            if not role:
                raise RuntimeError("存档缺少内部分档标记（lineage_role），拒绝混为主线恢复")
            if role != LINEAGE_MAINLINE:
                raise RuntimeError(f"对照分支存档不能作为主线恢复：lineage_role={role}")
            if st["parent_run_id"] or st["branch_id"] or st["branch_origin"]:
                raise RuntimeError("存档带有分支来源元数据，拒绝作为主线恢复")
            if st["interventions_count"] > 0:
                raise RuntimeError(f"存档包含外部干预记录（{st['interventions_count']} 条），拒绝作为主线恢复")
            self._validate_common_resume_state(
                st,
                expected_backend_kind=expected_backend_kind,
                expected_is_formal=expected_is_formal,
                expected_identity=expected_identity,
                expected_config=expected_config,
                expected_protocol_sha256=expected_protocol_sha256,
                expected_shared_maps_sha256=expected_shared_maps_sha256,
                require_neural_state=require_neural_state,
            )
            return st
        except Exception:
            self.close()
            raise

    def stamp_counterfactual_branch(
        self,
        *,
        branch: str,
        cut_after_tick: int,
        mutation_tick: int,
    ) -> dict[str, Any]:
        """Persist internal counterfactual lineage identity on an isolated cut copy (no history/state edit)."""
        if branch not in CF_BRANCH_NAMES:
            raise ValueError(f"未知对照分支名：{branch}")
        if not self.exists_db():
            raise FileNotFoundError(f"未找到待标记的对照副本数据库：{self.db_path}")
        self.acquire_lock()
        try:
            self.open_db_existing()
            assert self.conn is not None
            now = utc_now()
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                rows = self.conn.execute("SELECT key, value_text FROM meta WHERE value_text IS NOT NULL").fetchall()
                meta = {r["key"]: r["value_text"] for r in rows}
                if meta.get("schema_version") != str(SCHEMA_VERSION):
                    raise RuntimeError(f"schema_version_mismatch:{meta.get('schema_version')}")
                if meta.get("lineage_role") != LINEAGE_MAINLINE:
                    raise RuntimeError(f"cannot_restamp_non_mainline:{meta.get('lineage_role')}")
                if meta.get("parent_run_id") or meta.get("branch_id") or meta.get("branch_origin"):
                    raise RuntimeError("cannot_restamp_existing_branch_metadata")
                if meta.get("first_valid_mutation_seen") != "1":
                    raise RuntimeError("cut_missing_first_valid_mutation_flag")
                if int(meta["tick"]) != int(cut_after_tick):
                    raise RuntimeError(f"cut_tick_mismatch:{meta['tick']}!={cut_after_tick}")
                if meta.get("call_in_flight") == "1" or meta.get("failure_halted") == "1":
                    raise RuntimeError("cannot_stamp_halted_or_in_flight_copy")
                interventions_cnt = int(self.conn.execute("SELECT COUNT(*) FROM interventions").fetchone()[0])
                if interventions_cnt != 0:
                    raise RuntimeError(f"cut_already_has_interventions:{interventions_cnt}")

                parent_run_id = meta["run_id"]
                new_run_id = f"{parent_run_id}__cf_{branch}_cut{int(cut_after_tick)}"
                lineage_role = f"counterfactual_{branch}"
                origin = f"counterfactual_fork_tick{int(mutation_tick)}_cut{int(cut_after_tick)}"
                self._set_meta("run_id", new_run_id)
                self._set_meta("parent_run_id", parent_run_id)
                self._set_meta("lineage_role", lineage_role)
                self._set_meta("branch_id", branch)
                self._set_meta("branch_origin", origin)
                self._set_meta("updated_utc", now)
                self.conn.execute("COMMIT")
            except Exception:
                self.conn.execute("ROLLBACK")
                raise
            return {
                "run_id": new_run_id,
                "parent_run_id": parent_run_id,
                "lineage_role": lineage_role,
                "branch_id": branch,
                "branch_origin": origin,
            }
        finally:
            self.close()

    def open_counterfactual_branch_for_run(
        self,
        *,
        expected_branch: str,
        expected_parent_run_id: str,
        expected_backend_kind: str,
        expected_is_formal: bool,
        expected_identity: dict[str, Any],
        expected_config: dict[str, Any],
        expected_protocol_sha256: str = "",
        expected_shared_maps_sha256: str = "",
        require_neural_state: bool = True,
    ) -> dict[str, Any]:
        """Internal isolated entry to open a stamped counterfactual branch copy for execution only."""
        if expected_branch not in CF_BRANCH_NAMES:
            raise ValueError(f"未知对照分支名：{expected_branch}")
        if not expected_parent_run_id:
            raise ValueError("expected_parent_run_id 不能为空")
        if not self.exists_db():
            raise FileNotFoundError(f"未找到对照分支数据库：{self.db_path}")
        self.acquire_lock()
        try:
            self.open_db_existing()
            st = self.load_state()
            exp_role = f"counterfactual_{expected_branch}"
            if st["lineage_role"] != exp_role:
                raise RuntimeError(f"对照分支标记不符：{st['lineage_role']} != {exp_role}")
            if st["parent_run_id"] != str(expected_parent_run_id):
                raise RuntimeError(f"父运行标识不符：{st['parent_run_id']} != {expected_parent_run_id}")
            if st["branch_id"] != str(expected_branch) or not st["branch_origin"]:
                raise RuntimeError("对照分支来源元数据不完整")
            if st["run_id"] == st["parent_run_id"]:
                raise RuntimeError("对照分支 run_id 不能与父运行相同")
            if expected_branch == "real_consequence" and st["interventions_count"] != 0:
                raise RuntimeError("真实后果支不得包含外部干预")
            self._validate_common_resume_state(
                st,
                expected_backend_kind=expected_backend_kind,
                expected_is_formal=expected_is_formal,
                expected_identity=expected_identity,
                expected_config=expected_config,
                expected_protocol_sha256=expected_protocol_sha256,
                expected_shared_maps_sha256=expected_shared_maps_sha256,
                require_neural_state=require_neural_state,
            )
            return st
        except Exception:
            self.close()
            raise

    def pre_deduct_call(self, *, tick_at: int, next_decode_seq: int) -> tuple[int, int]:
        """Atomically verify clean boundary, deduct 1 call budget, and mark in-flight BEFORE calling model."""
        assert self.conn is not None
        now = utc_now()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            sv = self.conn.execute("SELECT value_text FROM meta WHERE key='schema_version'").fetchone()
            if sv is None or sv[0] != str(SCHEMA_VERSION):
                raise RuntimeError(f"schema_version_mismatch:{None if sv is None else sv[0]}")
            in_flight = self.conn.execute("SELECT value_text FROM meta WHERE key='call_in_flight'").fetchone()[0]
            if in_flight == "1":
                raise RuntimeError("call_already_in_flight")
            halted = self.conn.execute("SELECT value_text FROM meta WHERE key='failure_halted'").fetchone()[0]
            if halted == "1":
                raise RuntimeError("store_failure_halted")
            cur_tick = int(self.conn.execute("SELECT value_text FROM meta WHERE key='tick'").fetchone()[0])
            if int(tick_at) != cur_tick:
                raise RuntimeError(f"tick_mismatch:{int(tick_at)}!={cur_tick}")
            cur_seq = int(self.conn.execute("SELECT value_text FROM meta WHERE key='next_decode_seq'").fetchone()[0])
            if int(next_decode_seq) != cur_seq + 1:
                raise RuntimeError(f"decode_seq_mismatch:{int(next_decode_seq)}!={cur_seq + 1}")
            rem = int(self.conn.execute("SELECT value_text FROM meta WHERE key='call_budget_remaining'").fetchone()[0])
            ledger_sum = int(self.conn.execute("SELECT COALESCE(SUM(delta), 0) FROM call_ledger").fetchone()[0])
            if ledger_sum != rem:
                raise RuntimeError(f"call_ledger_mismatch:{ledger_sum}!={rem}")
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

    def apply_external_intervention(
        self,
        *,
        at_tick: int,
        branch: str,
        reason: str,
        new_objects: dict[str, dict[str, Any]],
        details: dict[str, Any] | None = None,
    ) -> None:
        """Apply an isolated external world-outcome intervention without altering ticks, ledger, version, or neural state."""
        assert self.conn is not None
        now = utc_now()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            sv = self.conn.execute("SELECT value_text FROM meta WHERE key='schema_version'").fetchone()
            if sv is None or sv[0] != str(SCHEMA_VERSION):
                raise RuntimeError(f"schema_version_mismatch:{None if sv is None else sv[0]}")
            cur_tick = int(self.conn.execute("SELECT value_text FROM meta WHERE key='tick'").fetchone()[0])
            if int(at_tick) != cur_tick:
                raise RuntimeError(f"intervention_tick_mismatch:{int(at_tick)}!={cur_tick}")
            in_flight = self.conn.execute("SELECT value_text FROM meta WHERE key='call_in_flight'").fetchone()[0]
            halted = self.conn.execute("SELECT value_text FROM meta WHERE key='failure_halted'").fetchone()[0]
            if in_flight == "1" or halted == "1":
                raise RuntimeError("cannot_intervene_on_halted_or_in_flight_store")
            role_row = self.conn.execute("SELECT value_text FROM meta WHERE key='lineage_role'").fetchone()
            role = None if role_row is None else role_row[0]
            allowed_intervene = ("counterfactual_cost_only_revoked", "counterfactual_same_cost_unrelated")
            if role not in allowed_intervene or role != f"counterfactual_{branch}":
                raise RuntimeError(f"intervention_forbidden_on_lineage:{role}_branch={branch}")

            existing_rows = self.conn.execute(
                "SELECT obj_key, x, y, shape, material, created_tick, updated_tick, origin FROM objects ORDER BY obj_key"
            ).fetchall()
            world_before = {
                r["obj_key"]: {"x": int(r["x"]), "y": int(r["y"]), "shape": r["shape"], "material": r["material"]}
                for r in existing_rows
            }
            existing_meta = {
                r["key"] if "key" in r.keys() else r["obj_key"]: (r["created_tick"], r["updated_tick"], r["origin"])
                for r in existing_rows
            }
            origin_tag = f"intervention_{branch}"
            self.conn.execute("DELETE FROM objects")
            for k, v in sorted(new_objects.items()):
                if k in existing_meta and world_before.get(k) == v:
                    ctick, utick, orig = existing_meta[k]
                elif k in existing_meta:
                    ctick, _ou, _oo = existing_meta[k]
                    utick, orig = int(at_tick), origin_tag
                else:
                    ctick, utick, orig = int(at_tick), int(at_tick), origin_tag
                self.conn.execute(
                    "INSERT INTO objects(obj_key, x, y, shape, material, created_tick, updated_tick, origin) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
                    (k, int(v["x"]), int(v["y"]), str(v["shape"]), str(v["material"]), int(ctick), int(utick), orig),
                )
            self.conn.execute(
                "INSERT INTO interventions(utc, at_tick, branch, reason, before_json, after_json, details_json) "
                "VALUES(?, ?, ?, ?, ?, ?, ?)",
                (
                    now,
                    int(at_tick),
                    str(branch),
                    str(reason),
                    json.dumps(world_before, ensure_ascii=False, sort_keys=True),
                    json.dumps(new_objects, ensure_ascii=False, sort_keys=True),
                    json.dumps(details or {}, ensure_ascii=False, sort_keys=True),
                ),
            )
            self._set_meta("updated_utc", now)
            self.conn.execute("COMMIT")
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
        is_call_commit: bool | None = None,
        mark_first_valid_mutation: dict[str, Any] | None = None,
        first_valid_mutation_cut_file: str | None = None,
    ) -> None:
        assert self.conn is not None
        now = utc_now()
        call_commit = bool(clear_in_flight) if is_call_commit is None else bool(is_call_commit)
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            sv = self.conn.execute("SELECT value_text FROM meta WHERE key='schema_version'").fetchone()
            if sv is None or sv[0] != str(SCHEMA_VERSION):
                raise RuntimeError(f"schema_version_mismatch:{None if sv is None else sv[0]}")
            cur_tick = int(self.conn.execute("SELECT value_text FROM meta WHERE key='tick'").fetchone()[0])
            cur_in_flight = self.conn.execute("SELECT value_text FROM meta WHERE key='call_in_flight'").fetchone()[0]
            cur_halted = self.conn.execute("SELECT value_text FROM meta WHERE key='failure_halted'").fetchone()[0]
            cur_rem = int(self.conn.execute("SELECT value_text FROM meta WHERE key='call_budget_remaining'").fetchone()[0])
            if int(tick_before) != cur_tick:
                raise RuntimeError(f"commit_tick_mismatch:{int(tick_before)}!={cur_tick}")
            if call_commit:
                if cur_in_flight != "1":
                    raise RuntimeError("call_commit_without_in_flight")
                if int(call_budget_after) != cur_rem or int(call_budget_before) != cur_rem + 1:
                    raise RuntimeError(
                        f"call_commit_budget_mismatch:before={call_budget_before},after={call_budget_after},cur={cur_rem}"
                    )
            else:
                if cur_in_flight == "1":
                    raise RuntimeError("non_call_commit_while_in_flight")
                if cur_halted == "1":
                    raise RuntimeError("non_call_commit_while_halted")
                if int(call_budget_before) != cur_rem or int(call_budget_after) != cur_rem:
                    raise RuntimeError(
                        f"non_call_commit_budget_mismatch:before={call_budget_before},after={call_budget_after},cur={cur_rem}"
                    )

            if mark_first_valid_mutation is not None:
                already = self.conn.execute(
                    "SELECT value_text FROM meta WHERE key='first_valid_mutation_seen'"
                ).fetchone()
                if already is not None and already[0] == "1":
                    raise RuntimeError("first_valid_mutation_already_recorded")
                self._set_meta("first_valid_mutation_seen", "1")
                self._set_meta(
                    "first_valid_mutation_json",
                    json.dumps(mark_first_valid_mutation, ensure_ascii=False, sort_keys=True),
                )
                if first_valid_mutation_cut_file:
                    self._set_meta("first_valid_mutation_cut_file", str(first_valid_mutation_cut_file))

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
                self._set_meta("rng_state_json", json.dumps(rng_state, ensure_ascii=False, sort_keys=True))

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
    home = Path(home_dir).expanduser().resolve()
    db = home / "world.sqlite3"
    lock_present = (home / "world.lock").exists()
    if not db.is_file():
        raise FileNotFoundError(f"未找到世界存档：{db}")
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "meta" not in tables:
            raise RuntimeError(f"不完整的世界数据库（缺少 meta）：{db}")
        meta = {r["key"]: r["value_text"] for r in con.execute("SELECT key, value_text FROM meta WHERE value_text IS NOT NULL").fetchall()}
        sv = meta.get("schema_version", "")
        if sv not in SUPPORTED_READONLY_SCHEMAS:
            raise RuntimeError(f"不支持的只读数据库版本：{sv}")
        objs = {
            r["obj_key"]: {"x": int(r["x"]), "y": int(r["y"]), "shape": r["shape"], "material": r["material"]}
            for r in con.execute("SELECT obj_key, x, y, shape, material FROM objects ORDER BY obj_key").fetchall()
        }
        tick = int(meta["tick"])
        vis, occ = split_visible_occluded(objs, tick)
        tick_rows = [dict(r) for r in con.execute("SELECT tick_after, status, reason, material_spent, call_budget_after FROM ticks ORDER BY seq DESC LIMIT 8").fetchall()]
        ledger_sum = int(con.execute("SELECT COALESCE(SUM(delta), 0) FROM call_ledger").fetchone()[0])
        total_ticks = int(con.execute("SELECT COUNT(*) FROM ticks").fetchone()[0])
        interventions_cnt = (
            int(con.execute("SELECT COUNT(*) FROM interventions").fetchone()[0])
            if "interventions" in tables
            else 0
        )
        blob_keys = {r[0] for r in con.execute("SELECT key FROM meta WHERE value_blob IS NOT NULL").fetchall()}
    finally:
        con.close()

    call_rem = int(meta["call_budget_remaining"])
    halted = meta["failure_halted"] == "1"
    in_flight = meta["call_in_flight"] == "1"
    lineage_role = meta.get("lineage_role") or None
    parent_run_id = meta.get("parent_run_id", "")
    branch_id = meta.get("branch_id", "")
    branch_origin = meta.get("branch_origin", "")
    if sv != str(SCHEMA_VERSION):
        resume_block = f"legacy_schema_v{sv}"
    elif not lineage_role:
        resume_block = "missing_lineage_role"
    elif lineage_role != LINEAGE_MAINLINE:
        resume_block = f"counterfactual_branch_not_mainline:{lineage_role}"
    elif parent_run_id or branch_id or branch_origin:
        resume_block = "branch_lineage_metadata_present"
    elif interventions_cnt > 0:
        resume_block = "interventions_present"
    elif lock_present:
        resume_block = "lock_file_present"
    elif in_flight:
        resume_block = "call_in_flight"
    elif halted:
        resume_block = "failure_halted"
    elif ledger_sum != call_rem:
        resume_block = "call_ledger_mismatch"
    elif not {"snn_arrays_blob", "assoc_arrays_blob"}.issubset(blob_keys):
        resume_block = "missing_neural_state"
    else:
        resume_block = None

    return {
        "schema_version": int(sv),
        "run_id": meta["run_id"],
        "lineage_role": lineage_role,
        "parent_run_id": parent_run_id,
        "branch_id": branch_id,
        "branch_origin": branch_origin,
        "is_formal": meta["is_formal"] == "1",
        "backend_kind": meta["backend_kind"],
        "tick": tick,
        "world_version": int(meta["world_version"]),
        "next_decode_seq": int(meta.get("next_decode_seq", "0")),
        "occluded_columns": list(occluded_columns(tick)),
        "material_remaining": int(meta["material_remaining"]),
        "material_initial": int(meta["material_initial"]),
        "call_budget_remaining": call_rem,
        "call_budget_ledger_sum": ledger_sum,
        "failure_halted": halted,
        "call_in_flight": in_flight,
        "lock_file_present": lock_present,
        "resumable": resume_block is None,
        "resume_block_reason": resume_block,
        "rng_policy": meta.get("rng_policy", "legacy_unused_initial_rng_blob" if sv == "1" else RNG_POLICY_DERIVED),
        "first_valid_mutation_seen": (meta.get("first_valid_mutation_seen") == "1") if sv == str(SCHEMA_VERSION) else None,
        "interventions_count": interventions_cnt,
        "visible_objects": vis,
        "occluded_objects": occ,
        "ticks_logged": total_ticks,
        "recent_ticks": list(reversed(tick_rows)),
        "public_speech_channel": False,
        "public_speech_note": "这一版没有公开表达机会",
    }
