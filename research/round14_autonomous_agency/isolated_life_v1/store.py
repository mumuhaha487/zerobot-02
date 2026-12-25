"""Atomic SQLite state store (schema v2) with lock-before-load and identity guards.

Strictly separates write-only human event records from runtime neural state:
resuming an individual loads only meta (SNN arrays, 64xd associative memory M
and scalars, RNG state, noise flag, budget, identity/config digests), never
past texts, histories, or outputs. Rejects schema v1, empty DBs, corrupt DBs,
concurrent writers, and cross-identity --status/--refill operations.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np

SCHEMA_VERSION = 2


class StoreError(RuntimeError):
    """Base error for state persistence problems."""


class ConcurrentWriterError(StoreError):
    """Another process already holds the exclusive writer lock on this home."""


class StateMismatchError(StoreError):
    """Saved backend, model identity, or protocol config does not match current run."""


class CorruptStateError(StoreError):
    """Archive is empty, incomplete, wrong schema, or corrupt; never silently reset."""


class ArchiveExistsError(StoreError):
    """Refused to overwrite an existing archive when --new was requested."""


class ArchiveMissingError(StoreError):
    """Requested archive does not exist."""


def default_home_for_backend(backend_choice: str) -> Path:
    if backend_choice == "formal":
        sub = "isolated_life_v1_formal"
    elif backend_choice == "dev-cuda":
        sub = "isolated_life_v1_dev_cuda"
    else:
        sub = "isolated_life_v1_dev"
    local = os.environ.get("LOCALAPPDATA")
    if local:
        return Path(local) / "ZeroBot02" / sub
    return Path.home() / ".local" / "share" / "zerobot02" / sub


def default_dev_home() -> Path:
    return default_home_for_backend("dev")


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_run_id(backend_kind: str) -> str:
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if backend_kind == "formal_yi15_9b_v18":
        tag = "formal"
    elif backend_kind == "dev_qwen25_05b_cuda":
        tag = "dev_cuda"
    else:
        tag = "dev"
    return f"island2_{tag}_{stamp}"


def canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def encode_npz_arrays(arrays: dict[str, np.ndarray]) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, **{k: np.ascontiguousarray(v) for k, v in arrays.items()})
    return buf.getvalue()


def decode_npz_arrays(blob: bytes, label: str = "SNN") -> dict[str, np.ndarray]:
    try:
        with np.load(io.BytesIO(blob), allow_pickle=False) as z:
            return {k: np.array(z[k], copy=True) for k in z.files}
    except Exception as exc:
        raise CorruptStateError(f"{label} 状态数组损坏，拒绝重置：{type(exc).__name__}: {exc}") from exc


def encode_matrix(mat: np.ndarray) -> bytes:
    return np.ascontiguousarray(mat, dtype=np.float64).tobytes()


def decode_matrix(blob: bytes, rows: int, cols: int) -> np.ndarray:
    expected = int(rows) * int(cols) * 8
    if len(blob) != expected:
        raise CorruptStateError(f"关联记忆矩阵长度不符（期望 {expected} 字节，实际 {len(blob)} 字节），拒绝重置。")
    arr = np.frombuffer(blob, dtype=np.float64).reshape((int(rows), int(cols))).copy()
    if not np.all(np.isfinite(arr)):
        raise CorruptStateError("关联记忆矩阵含非有限值，拒绝重置。")
    return arr


class ExclusiveFileLock:
    """Cross-platform non-blocking exclusive writer lock."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fh: Any = None

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fh = self.path.open("a+b")
        try:
            fh.seek(0, os.SEEK_END)
            if fh.tell() == 0:
                fh.write(b"0")
                fh.flush()
            fh.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fh.seek(0)
            fh.truncate()
            fh.write(f"pid={os.getpid()} utc={utc_now()}\n".encode("ascii"))
            fh.flush()
            self._fh = fh
        except OSError as exc:
            fh.close()
            raise ConcurrentWriterError(
                f"存档已被其他进程锁定：{self.path}（拒绝并发写入或重复启动，未加载模型）。"
            ) from exc

    def release(self) -> None:
        if self._fh is None:
            return
        fh = self._fh
        self._fh = None
        try:
            fh.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()

    def __enter__(self) -> "ExclusiveFileLock":
        self.acquire()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.release()


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value_text TEXT,
    value_blob BLOB
);
CREATE TABLE IF NOT EXISTS inputs_seen (
    event_id TEXT PRIMARY KEY,
    created_utc TEXT NOT NULL,
    step_at INTEGER NOT NULL,
    text_sha256 TEXT NOT NULL,
    token_count INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    utc TEXT NOT NULL,
    step_at INTEGER NOT NULL,
    kind TEXT NOT NULL,
    status TEXT NOT NULL,
    wake_reason TEXT,
    input_source TEXT,
    input_token_ids_json TEXT,
    output_token_ids_json TEXT,
    output_text TEXT,
    finish_reason TEXT,
    dtype TEXT,
    pre_add_norm REAL,
    effective_delta_norm REAL,
    changed_values INTEGER,
    writeback_count INTEGER,
    error TEXT,
    budget_before INTEGER,
    budget_after INTEGER,
    meta_json TEXT
);
CREATE TABLE IF NOT EXISTS budget_ledger (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    utc TEXT NOT NULL,
    delta INTEGER NOT NULL,
    reason TEXT NOT NULL,
    balance_after INTEGER NOT NULL
);
"""


def _connect_rw(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=5.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=FULL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def _connect_ro(db_path: Path) -> sqlite3.Connection:
    if not db_path.is_file():
        raise ArchiveMissingError(f"存档不存在：{db_path}")
    uri = db_path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    return conn


def _verify_integrity(conn: sqlite3.Connection) -> None:
    try:
        rows = conn.execute("PRAGMA integrity_check;").fetchall()
    except sqlite3.DatabaseError as exc:
        raise CorruptStateError(f"SQLite 存档无法读取或已损坏：{exc}") from exc
    if not rows or str(rows[0][0]).lower() != "ok":
        raise CorruptStateError(f"SQLite 完整性校验失败：{rows[:3]}")


def _read_meta_map(conn: sqlite3.Connection) -> dict[str, sqlite3.Row]:
    try:
        rows = conn.execute("SELECT key, value_text, value_blob FROM meta").fetchall()
    except sqlite3.DatabaseError as exc:
        raise CorruptStateError(f"存档缺少元数据表或表已损坏（拒绝静默重置）：{exc}") from exc
    if not rows:
        raise CorruptStateError("存档元数据为空（空库或不完整库），拒绝静默重置。")
    return {str(r["key"]): r for r in rows}


def _set_text(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO meta(key, value_text, value_blob) VALUES(?, ?, NULL) "
        "ON CONFLICT(key) DO UPDATE SET value_text=excluded.value_text, value_blob=NULL",
        (key, str(value)),
    )


def _set_blob(conn: sqlite3.Connection, key: str, value: bytes) -> None:
    conn.execute(
        "INSERT INTO meta(key, value_text, value_blob) VALUES(?, NULL, ?) "
        "ON CONFLICT(key) DO UPDATE SET value_text=NULL, value_blob=excluded.value_blob",
        (key, sqlite3.Binary(value)),
    )


_REQUIRED_META_KEYS = (
    "schema_version",
    "run_id",
    "backend_kind",
    "is_formal",
    "identity_json",
    "config_json",
    "identity_sha256",
    "config_sha256",
    "step_count",
    "perception_count",
    "generation_calls_total",
    "budget_remaining",
    "budget_spent",
    "budget_granted_total",
    "next_decode_seq",
    "failure_halted",
    "call_in_flight",
    "noise_enabled",
    "rng_state_json",
    "snn_arrays_blob",
    "assoc_matrix_blob",
    "assoc_rows",
    "assoc_cols",
    "assoc_mass",
    "assoc_nbar",
    "assoc_episodes_written",
)


def _validate_meta(meta: dict[str, sqlite3.Row]) -> None:
    if "schema_version" not in meta:
        raise CorruptStateError("存档缺少 schema_version（空库或不完整库），拒绝静默重置。")
    try:
        ver = int(meta["schema_version"]["value_text"])
    except Exception as exc:
        raise CorruptStateError("schema_version 字段异常，拒绝重置。") from exc
    if ver != SCHEMA_VERSION:
        raise CorruptStateError(
            f"不支持的存档 schema 版本：{ver}（当前仅支持 v{SCHEMA_VERSION}，拒绝隐式复用旧 schema）。"
        )
    missing = [k for k in _REQUIRED_META_KEYS if k not in meta]
    if missing:
        raise CorruptStateError(f"存档缺少关键字段（不完整库），拒绝重置：{missing}")
    _ = decode_npz_arrays(bytes(meta["snn_arrays_blob"]["value_blob"]), "SNN")
    rows = int(meta["assoc_rows"]["value_text"])
    cols = int(meta["assoc_cols"]["value_text"])
    _ = decode_matrix(bytes(meta["assoc_matrix_blob"]["value_blob"]), rows, cols)
    try:
        json.loads(meta["rng_state_json"]["value_text"])
        json.loads(meta["identity_json"]["value_text"])
        json.loads(meta["config_json"]["value_text"])
        float(meta["assoc_mass"]["value_text"])
        float(meta["assoc_nbar"]["value_text"])
    except Exception as exc:
        raise CorruptStateError(f"存档元数据损坏，拒绝重置：{exc}") from exc


def _check_backend_kind(saved_kind: str, expected_backend_kind: str | None) -> None:
    if expected_backend_kind is not None and saved_kind != expected_backend_kind:
        raise StateMismatchError(
            f"后端身份不匹配，拒绝跨身份操作或降级：存档为 {saved_kind}，请求为 {expected_backend_kind}。"
        )


def read_status_readonly(
    home: Path,
    *,
    expected_backend_kind: str | None = None,
    recent_limit: int = 10,
    speech_limit: int = 6,
) -> dict[str, Any]:
    """Read individual status and separate recent real speeches WITHOUT loading any model."""
    db_path = Path(home) / "island.sqlite3"
    conn = _connect_ro(db_path)
    try:
        _verify_integrity(conn)
        meta = _read_meta_map(conn)
        _validate_meta(meta)
        saved_kind = str(meta["backend_kind"]["value_text"])
        _check_backend_kind(saved_kind, expected_backend_kind)

        rows = int(meta["assoc_rows"]["value_text"])
        cols = int(meta["assoc_cols"]["value_text"])
        snn_arrays = decode_npz_arrays(bytes(meta["snn_arrays_blob"]["value_blob"]), "SNN")
        assoc_m = decode_matrix(bytes(meta["assoc_matrix_blob"]["value_blob"]), rows, cols)
        ident = json.loads(meta["identity_json"]["value_text"])
        cfg = json.loads(meta["config_json"]["value_text"])

        sel = (
            "SELECT seq, utc, step_at, kind, status, wake_reason, input_source, "
            "output_text, finish_reason, dtype, pre_add_norm, effective_delta_norm, "
            "changed_values, writeback_count, error, budget_before, budget_after, meta_json "
            "FROM events "
        )
        recent_rows = conn.execute(sel + "ORDER BY seq DESC LIMIT ?", (int(recent_limit),)).fetchall()
        speech_rows = conn.execute(
            sel + "WHERE kind='wake_call' ORDER BY seq DESC LIMIT ?", (int(speech_limit),)
        ).fetchall()
        counts_rows = conn.execute(
            "SELECT kind, status, COUNT(*) AS cnt FROM events GROUP BY kind, status ORDER BY kind, status"
        ).fetchall()
        ledger_rows = conn.execute(
            "SELECT seq, utc, delta, reason, balance_after FROM budget_ledger ORDER BY seq DESC LIMIT 10"
        ).fetchall()
        return {
            "home": str(Path(home).resolve()),
            "schema_version": SCHEMA_VERSION,
            "run_id": meta["run_id"]["value_text"],
            "created_utc": meta["created_utc"]["value_text"] if "created_utc" in meta else None,
            "updated_utc": meta["updated_utc"]["value_text"] if "updated_utc" in meta else None,
            "backend_kind": saved_kind,
            "is_formal": meta["is_formal"]["value_text"] == "1",
            "identity_sha256": meta["identity_sha256"]["value_text"],
            "config_sha256": meta["config_sha256"]["value_text"],
            "identity": ident,
            "config": cfg,
            "step_count": int(meta["step_count"]["value_text"]),
            "perception_count": int(meta["perception_count"]["value_text"]),
            "generation_calls_total": int(meta["generation_calls_total"]["value_text"]),
            "budget_remaining": int(meta["budget_remaining"]["value_text"]),
            "budget_spent": int(meta["budget_spent"]["value_text"]),
            "budget_granted_total": int(meta["budget_granted_total"]["value_text"]),
            "failure_halted": meta["failure_halted"]["value_text"] == "1",
            "call_in_flight": meta["call_in_flight"]["value_text"] == "1",
            "noise_enabled": meta["noise_enabled"]["value_text"] == "1",
            "snn_r_trace_l2": float(np.linalg.norm(snn_arrays["r_trace"])),
            "snn_v_mem_l2": float(np.linalg.norm(snn_arrays["v_mem"])),
            "assoc_matrix_fro": float(np.linalg.norm(assoc_m)),
            "assoc_mass": float(meta["assoc_mass"]["value_text"]),
            "assoc_nbar": float(meta["assoc_nbar"]["value_text"]),
            "assoc_episodes_written": int(meta["assoc_episodes_written"]["value_text"]),
            "event_counts": [dict(r) for r in counts_rows],
            "recent_speeches": [dict(r) for r in reversed(speech_rows)],
            "recent_events": [dict(r) for r in reversed(recent_rows)],
            "recent_ledger": [dict(r) for r in reversed(ledger_rows)],
        }
    finally:
        conn.close()


def refill_budget_standalone(
    home: Path,
    amount: int,
    *,
    expected_backend_kind: str | None = None,
    reason: str = "user_explicit_refill",
) -> dict[str, Any]:
    """Atomically add budget without loading any model (checks lock, schema, backend identity)."""
    if amount <= 0:
        raise StoreError("补给数量必须为正整数。")
    home_p = Path(home)
    db_path = home_p / "island.sqlite3"
    if not db_path.is_file():
        raise ArchiveMissingError(f"存档不存在：{db_path}")
    with ExclusiveFileLock(home_p / "island.lock"):
        conn = _connect_rw(db_path)
        try:
            _verify_integrity(conn)
            conn.execute("BEGIN IMMEDIATE")
            meta = _read_meta_map(conn)
            _validate_meta(meta)
            _check_backend_kind(str(meta["backend_kind"]["value_text"]), expected_backend_kind)
            rem = int(meta["budget_remaining"]["value_text"]) + int(amount)
            granted = int(meta["budget_granted_total"]["value_text"]) + int(amount)
            now = utc_now()
            _set_text(conn, "budget_remaining", str(rem))
            _set_text(conn, "budget_granted_total", str(granted))
            _set_text(conn, "updated_utc", now)
            conn.execute(
                "INSERT INTO budget_ledger(utc, delta, reason, balance_after) VALUES(?, ?, ?, ?)",
                (now, int(amount), str(reason), rem),
            )
            conn.execute("COMMIT")
            return {
                "backend_kind": str(meta["backend_kind"]["value_text"]),
                "budget_remaining": rem,
                "budget_granted_total": granted,
                "delta": int(amount),
                "utc": now,
            }
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()


class IslandStore:
    """Exclusive write handle supporting lock-and-precheck BEFORE loading model weights."""

    def __init__(self, home: Path) -> None:
        self.home = Path(home)
        self.db_path = self.home / "island.sqlite3"
        self.lock = ExclusiveFileLock(self.home / "island.lock")
        self.conn: sqlite3.Connection | None = None

    def open_and_lock(self) -> None:
        self.home.mkdir(parents=True, exist_ok=True)
        self.lock.acquire()
        try:
            existed = self.db_path.exists()
            self.conn = _connect_rw(self.db_path) if existed else None
            if existed:
                assert self.conn is not None
                _verify_integrity(self.conn)
                meta = _read_meta_map(self.conn)
                _validate_meta(meta)
        except Exception:
            self.close()
            raise

    def precheck_before_model_load(
        self,
        *,
        create_new: bool,
        expected_backend_kind: str,
    ) -> dict[str, Any] | None:
        """Called AFTER lock acquisition and BEFORE loading heavy model weights."""
        if self.db_path.exists():
            if create_new:
                raise ArchiveExistsError(f"存档已存在，拒绝覆盖（未加载模型）：{self.db_path}")
            assert self.conn is not None
            _verify_integrity(self.conn)
            meta = _read_meta_map(self.conn)
            _validate_meta(meta)
            saved_kind = str(meta["backend_kind"]["value_text"])
            _check_backend_kind(saved_kind, expected_backend_kind)
            return {
                "run_id": str(meta["run_id"]["value_text"]),
                "backend_kind": saved_kind,
                "identity_sha256": str(meta["identity_sha256"]["value_text"]),
                "config_sha256": str(meta["config_sha256"]["value_text"]),
            }
        return None

    def close(self) -> None:
        if self.conn is not None:
            try:
                self.conn.close()
            finally:
                self.conn = None
        self.lock.release()

    def exists_file(self) -> bool:
        return self.db_path.exists()

    def init_new(
        self,
        *,
        backend_kind: str,
        is_formal: bool,
        identity: dict[str, Any],
        config: dict[str, Any],
        assoc_rows: int,
        assoc_cols: int,
        snn_arrays: dict[str, np.ndarray],
        assoc_matrix: np.ndarray,
        rng_state: dict[str, Any],
        initial_budget: int,
        noise_enabled: bool,
    ) -> dict[str, Any]:
        if self.db_path.exists():
            raise ArchiveExistsError(f"存档已存在，拒绝覆盖：{self.db_path}")
        if initial_budget < 0:
            raise StoreError("初始预算不能为负数。")
        self.conn = _connect_rw(self.db_path)
        run_id = make_run_id(backend_kind)
        id_sha = canonical_sha256(identity)
        cfg_sha = canonical_sha256(config)
        now = utc_now()
        try:
            self.conn.executescript(_SCHEMA_SQL)
            self.conn.execute("BEGIN IMMEDIATE")
            _set_text(self.conn, "schema_version", str(SCHEMA_VERSION))
            _set_text(self.conn, "run_id", run_id)
            _set_text(self.conn, "created_utc", now)
            _set_text(self.conn, "updated_utc", now)
            _set_text(self.conn, "backend_kind", backend_kind)
            _set_text(self.conn, "is_formal", "1" if is_formal else "0")
            _set_text(self.conn, "identity_json", json.dumps(identity, ensure_ascii=False, sort_keys=True))
            _set_text(self.conn, "config_json", json.dumps(config, ensure_ascii=False, sort_keys=True))
            _set_text(self.conn, "identity_sha256", id_sha)
            _set_text(self.conn, "config_sha256", cfg_sha)
            _set_text(self.conn, "assoc_rows", str(int(assoc_rows)))
            _set_text(self.conn, "assoc_cols", str(int(assoc_cols)))
            _set_text(self.conn, "assoc_mass", "0.0")
            _set_text(self.conn, "assoc_nbar", "0.0")
            _set_text(self.conn, "assoc_episodes_written", "0")
            _set_text(self.conn, "step_count", "0")
            _set_text(self.conn, "perception_count", "0")
            _set_text(self.conn, "generation_calls_total", "0")
            _set_text(self.conn, "budget_remaining", str(int(initial_budget)))
            _set_text(self.conn, "budget_spent", "0")
            _set_text(self.conn, "budget_granted_total", str(int(initial_budget)))
            _set_text(self.conn, "next_decode_seq", "0")
            _set_text(self.conn, "failure_halted", "0")
            _set_text(self.conn, "call_in_flight", "0")
            _set_text(self.conn, "noise_enabled", "1" if noise_enabled else "0")
            _set_text(self.conn, "rng_state_json", json.dumps(rng_state))
            _set_blob(self.conn, "snn_arrays_blob", encode_npz_arrays(snn_arrays))
            _set_blob(self.conn, "assoc_matrix_blob", encode_matrix(assoc_matrix))
            self.conn.execute(
                "INSERT INTO budget_ledger(utc, delta, reason, balance_after) VALUES(?, ?, ?, ?)",
                (now, int(initial_budget), "initial_new_individual", int(initial_budget)),
            )
            self.conn.execute("COMMIT")
        except Exception:
            if self.conn.in_transaction:
                self.conn.execute("ROLLBACK")
            raise
        return self.load_and_verify(
            expected_backend_kind=backend_kind,
            expected_identity=identity,
            expected_config=config,
            expected_assoc_rows=assoc_rows,
            expected_assoc_cols=assoc_cols,
        )

    def load_and_verify(
        self,
        *,
        expected_backend_kind: str,
        expected_identity: dict[str, Any],
        expected_config: dict[str, Any],
        expected_assoc_rows: int,
        expected_assoc_cols: int,
    ) -> dict[str, Any]:
        assert self.conn is not None
        _verify_integrity(self.conn)
        meta = _read_meta_map(self.conn)
        _validate_meta(meta)

        saved_backend = str(meta["backend_kind"]["value_text"])
        saved_id_sha = str(meta["identity_sha256"]["value_text"])
        saved_cfg_sha = str(meta["config_sha256"]["value_text"])
        saved_rows = int(meta["assoc_rows"]["value_text"])
        saved_cols = int(meta["assoc_cols"]["value_text"])
        exp_id_sha = canonical_sha256(expected_identity)
        exp_cfg_sha = canonical_sha256(expected_config)

        _check_backend_kind(saved_backend, expected_backend_kind)
        if saved_rows != int(expected_assoc_rows) or saved_cols != int(expected_assoc_cols):
            raise StateMismatchError(
                f"关联记忆矩阵维度不匹配：存档 ({saved_rows},{saved_cols}) != 当前 ({expected_assoc_rows},{expected_assoc_cols})。"
            )
        if saved_id_sha != exp_id_sha:
            raise StateMismatchError(
                f"模型身份/指纹不匹配，拒绝续接：存档 {saved_id_sha[:12]} != 当前 {exp_id_sha[:12]}。"
            )
        if saved_cfg_sha != exp_cfg_sha:
            raise StateMismatchError(
                f"协议/运行配置不匹配，拒绝续接：存档 {saved_cfg_sha[:12]} != 当前 {exp_cfg_sha[:12]}。"
            )

        return {
            "run_id": str(meta["run_id"]["value_text"]),
            "backend_kind": saved_backend,
            "is_formal": meta["is_formal"]["value_text"] == "1",
            "identity_sha256": saved_id_sha,
            "config_sha256": saved_cfg_sha,
            "step_count": int(meta["step_count"]["value_text"]),
            "perception_count": int(meta["perception_count"]["value_text"]),
            "generation_calls_total": int(meta["generation_calls_total"]["value_text"]),
            "budget_remaining": int(meta["budget_remaining"]["value_text"]),
            "budget_spent": int(meta["budget_spent"]["value_text"]),
            "budget_granted_total": int(meta["budget_granted_total"]["value_text"]),
            "next_decode_seq": int(meta["next_decode_seq"]["value_text"]),
            "failure_halted": meta["failure_halted"]["value_text"] == "1",
            "call_in_flight": meta["call_in_flight"]["value_text"] == "1",
            "noise_enabled": meta["noise_enabled"]["value_text"] == "1",
            "rng_state": json.loads(meta["rng_state_json"]["value_text"]),
            "snn_arrays": decode_npz_arrays(bytes(meta["snn_arrays_blob"]["value_blob"]), "SNN"),
            "assoc_matrix": decode_matrix(bytes(meta["assoc_matrix_blob"]["value_blob"]), saved_rows, saved_cols),
            "assoc_mass": float(meta["assoc_mass"]["value_text"]),
            "assoc_nbar": float(meta["assoc_nbar"]["value_text"]),
            "assoc_episodes_written": int(meta["assoc_episodes_written"]["value_text"]),
        }

    def has_event_id(self, event_id: str) -> bool:
        assert self.conn is not None
        row = self.conn.execute("SELECT 1 FROM inputs_seen WHERE event_id = ?", (event_id,)).fetchone()
        return row is not None

    def commit_snapshot(
        self,
        *,
        step_count: int,
        perception_count: int,
        generation_calls_total: int,
        budget_remaining: int,
        budget_spent: int,
        budget_granted_total: int,
        next_decode_seq: int,
        failure_halted: bool,
        call_in_flight: bool,
        noise_enabled: bool,
        rng_state: dict[str, Any],
        snn_arrays: dict[str, np.ndarray],
        assoc_matrix: np.ndarray,
        assoc_mass: float,
        assoc_nbar: float,
        assoc_episodes_written: int,
        seen_event: dict[str, Any] | None = None,
        event_row: dict[str, Any] | None = None,
        update_event_seq: int | None = None,
        ledger_row: dict[str, Any] | None = None,
    ) -> int | None:
        assert self.conn is not None
        now = utc_now()
        out_seq: int | None = update_event_seq
        try:
            self.conn.execute("BEGIN IMMEDIATE")
            if seen_event is not None:
                self.conn.execute(
                    "INSERT INTO inputs_seen(event_id, created_utc, step_at, text_sha256, token_count) "
                    "VALUES(?, ?, ?, ?, ?)",
                    (
                        str(seen_event["event_id"]),
                        now,
                        int(step_count),
                        str(seen_event["text_sha256"]),
                        int(seen_event["token_count"]),
                    ),
                )
            _set_text(self.conn, "updated_utc", now)
            _set_text(self.conn, "step_count", str(int(step_count)))
            _set_text(self.conn, "perception_count", str(int(perception_count)))
            _set_text(self.conn, "generation_calls_total", str(int(generation_calls_total)))
            _set_text(self.conn, "budget_remaining", str(int(budget_remaining)))
            _set_text(self.conn, "budget_spent", str(int(budget_spent)))
            _set_text(self.conn, "budget_granted_total", str(int(budget_granted_total)))
            _set_text(self.conn, "next_decode_seq", str(int(next_decode_seq)))
            _set_text(self.conn, "failure_halted", "1" if failure_halted else "0")
            _set_text(self.conn, "call_in_flight", "1" if call_in_flight else "0")
            _set_text(self.conn, "noise_enabled", "1" if noise_enabled else "0")
            _set_text(self.conn, "rng_state_json", json.dumps(rng_state))
            _set_blob(self.conn, "snn_arrays_blob", encode_npz_arrays(snn_arrays))
            _set_blob(self.conn, "assoc_matrix_blob", encode_matrix(assoc_matrix))
            _set_text(self.conn, "assoc_mass", repr(float(assoc_mass)))
            _set_text(self.conn, "assoc_nbar", repr(float(assoc_nbar)))
            _set_text(self.conn, "assoc_episodes_written", str(int(assoc_episodes_written)))
            if ledger_row is not None:
                self.conn.execute(
                    "INSERT INTO budget_ledger(utc, delta, reason, balance_after) VALUES(?, ?, ?, ?)",
                    (now, int(ledger_row["delta"]), str(ledger_row["reason"]), int(ledger_row["balance_after"])),
                )
            if event_row is not None:
                if update_event_seq is not None:
                    self.conn.execute(
                        "UPDATE events SET utc=?, status=?, input_source=?, input_token_ids_json=?, "
                        "output_token_ids_json=?, output_text=?, finish_reason=?, dtype=?, "
                        "pre_add_norm=?, effective_delta_norm=?, changed_values=?, writeback_count=?, "
                        "error=?, budget_before=?, budget_after=?, meta_json=? WHERE seq=?",
                        (
                            now,
                            str(event_row["status"]),
                            event_row.get("input_source"),
                            json.dumps(event_row.get("input_token_ids") or [], ensure_ascii=False),
                            json.dumps(event_row.get("output_token_ids") or [], ensure_ascii=False),
                            event_row.get("output_text") or "",
                            event_row.get("finish_reason"),
                            event_row.get("dtype"),
                            event_row.get("pre_add_norm"),
                            event_row.get("effective_delta_norm"),
                            event_row.get("changed_values"),
                            event_row.get("writeback_count"),
                            event_row.get("error") or "",
                            event_row.get("budget_before"),
                            event_row.get("budget_after"),
                            json.dumps(event_row.get("meta") or {}, ensure_ascii=False),
                            int(update_event_seq),
                        ),
                    )
                else:
                    cur = self.conn.execute(
                        "INSERT INTO events("
                        "utc, step_at, kind, status, wake_reason, input_source, "
                        "input_token_ids_json, output_token_ids_json, output_text, finish_reason, "
                        "dtype, pre_add_norm, effective_delta_norm, changed_values, writeback_count, "
                        "error, budget_before, budget_after, meta_json"
                        ") VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            now,
                            int(step_count),
                            str(event_row["kind"]),
                            str(event_row["status"]),
                            event_row.get("wake_reason"),
                            event_row.get("input_source"),
                            json.dumps(event_row.get("input_token_ids") or [], ensure_ascii=False),
                            json.dumps(event_row.get("output_token_ids") or [], ensure_ascii=False),
                            event_row.get("output_text") or "",
                            event_row.get("finish_reason"),
                            event_row.get("dtype"),
                            event_row.get("pre_add_norm"),
                            event_row.get("effective_delta_norm"),
                            event_row.get("changed_values"),
                            event_row.get("writeback_count"),
                            event_row.get("error") or "",
                            event_row.get("budget_before"),
                            event_row.get("budget_after"),
                            json.dumps(event_row.get("meta") or {}, ensure_ascii=False),
                        ),
                    )
                    out_seq = int(cur.lastrowid)
            self.conn.execute("COMMIT")
            return out_seq
        except Exception:
            if self.conn.in_transaction:
                self.conn.execute("ROLLBACK")
            raise
