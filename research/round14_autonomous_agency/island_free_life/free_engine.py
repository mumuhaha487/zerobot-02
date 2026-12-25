"""Continuous free-life runtime with lossless chunked KV, native EOS sampling, evolved RNG persistence,
in-context layer-18 writeback, honest rolling context archival, and user-safe pause/stop/resume.

Zero researcher call budgets, zero fixed token caps (24/32/48/96/110/256/1024), zero cooldowns,
zero stop strings, zero artificial repetition penalty or top_p truncation in primary `native_eos_only` mode.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import secrets
import sqlite3
import sys
import time
from typing import Any, Callable

import numpy as np

HERE = Path(__file__).resolve().parent
R14_ROOT = HERE.parent
ST_ROOT = R14_ROOT / "island_scene_trace"
SNN_ROOT = R14_ROOT / "snn_reentry"
for _p in (str(HERE), str(ST_ROOT), str(SNN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from open_world import (  # type: ignore
    apply_submission_atomic,
    ensure_open_world_schema,
    list_active_entries,
    list_public_inbox,
    parse_independent_submission_channel,
    utc_now,
)
from reentry.sampling import sample_next_token  # type: ignore
from scene_memory import (  # type: ignore
    CenteredDeltaState,
    CenteredEpisodeAccumulator,
    PlasticSNN,
    compute_fusion_alpha,
    project_hidden,
    read_centered_delta,
    write_centered_delta,
)

FREE_SCHEMA_VERSION = 1
SAMPLING_NATIVE = "native_eos_only"
SAMPLING_LEGACY_CTRL = "legacy_sampling_control"
TRANSIENT_ID_KEYS = frozenset({"load_elapsed_sec", "cuda_allocated_after_load_mb", "cuda_max_alloc_mb", "cuda_alloc_mb"})

SAMPLING_PRESETS = {
    SAMPLING_NATIVE: {"temperature": 1.0, "top_p": 1.0, "repetition_penalty": 1.0},
    SAMPLING_LEGACY_CTRL: {"temperature": 0.8, "top_p": 0.9, "repetition_penalty": 1.05},
}


def canonical_identity(identity: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in identity.items() if k not in TRANSIENT_ID_KEYS}


def canonical_sha256(obj: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _pack_npz(arrays: dict[str, np.ndarray]) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def _unpack_npz(raw: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def _assoc_to_arrays(st: CenteredDeltaState) -> dict[str, np.ndarray]:
    return {
        "m_mat": st.m_mat.astype(np.float64),
        "h_mu": st.h_mu.astype(np.float64),
        "nbar": np.array([st.nbar], dtype=np.float64),
        "episodes_written": np.array([st.episodes_written], dtype=np.int64),
    }


def _assoc_from_arrays(arrays: dict[str, np.ndarray]) -> CenteredDeltaState:
    return CenteredDeltaState(
        m_mat=arrays["m_mat"].astype(np.float64, copy=True),
        h_mu=arrays["h_mu"].astype(np.float64, copy=True),
        nbar=float(arrays["nbar"][0]),
        episodes_written=int(arrays["episodes_written"][0]),
    )


def _snn_from_arrays(cfg: Any, seed: int, arrays: dict[str, np.ndarray]) -> PlasticSNN:
    snn = PlasticSNN(cfg, seed)
    for k in ("w_rec", "input_weights", "v_mem", "refractory", "last_spikes", "pre_trace", "post_trace", "r_trace"):
        setattr(snn, k, arrays[k].copy())
    return snn


def _kv_length(past_kv: Any) -> int:
    if past_kv is None:
        return 0
    if hasattr(past_kv, "get_seq_length"):
        return int(past_kv.get_seq_length())
    if isinstance(past_kv, dict) and "len" in past_kv:
        return int(past_kv["len"])
    # HF legacy tuple cache: ((k, v), ...) with shape [batch, heads, seq, dim]
    return int(past_kv[0][0].shape[2])


def make_free_config(
    *,
    backend_kind: str,
    sampling_mode: str,
    model_max_ctx: int,
    chunk_size: int,
    layer_index: int,
    proto: Any,
    maps: Any,
    enable_layer18_mod: bool,
    allow_non_spike_after_event: bool,
    decode_seed: int,
    noise_seed: int,
    noise_sigma: float,
    keep_eos_in_context: bool = True,
) -> dict[str, Any]:
    if sampling_mode not in SAMPLING_PRESETS:
        raise ValueError(f"unknown sampling_mode: {sampling_mode}")
    sp = SAMPLING_PRESETS[sampling_mode]
    return {
        "free_schema_version": FREE_SCHEMA_VERSION,
        "backend_kind": str(backend_kind),
        "sampling_mode": sampling_mode,
        "temperature": float(sp["temperature"]),
        "top_p": float(sp["top_p"]),
        "repetition_penalty": float(sp["repetition_penalty"]),
        "stop_strings": [],
        "model_max_ctx": int(model_max_ctx),
        "chunk_size": int(chunk_size),
        "layer_index": int(layer_index),
        "enable_layer18_mod": bool(enable_layer18_mod),
        "allow_non_spike_after_event": bool(allow_non_spike_after_event),
        "keep_eos_in_context": bool(keep_eos_in_context),
        "decode_seed_init": int(decode_seed),
        "noise_seed_init": int(noise_seed),
        "noise_sigma": float(noise_sigma),
        "snn_init_seed": int(proto.seeds.snn_init),
        "protocol_sha256": str(proto.config_sha256),
        "shared_maps_sha256": str(maps.digest),
        "call_budget_enabled": False,
        "token_cap_enabled": False,
        "cooldown_enabled": False,
        "context_source": "natural_continuous_kv",
        "rng_policy": "evolved_pcg64_persisted_decode_and_noise",
        "public_auto_mirror": False,
    }


class FreeLifeStore:
    """Single-writer atomic SQLite WAL archive for a continuous open-ended individual."""

    def __init__(self, home_dir: str | Path) -> None:
        self.home_dir = Path(home_dir).expanduser().resolve()
        self.db_path = self.home_dir / "free_life.sqlite3"
        self.lock_path = self.home_dir / "free_life.lock"
        self.control_dir = self.home_dir / "control"
        self.pause_flag = self.control_dir / "pause.flag"
        self.stop_flag = self.control_dir / "stop.flag"
        self.inbox_events_dir = self.control_dir / "inbox_events"
        self.inbox_mirror_path = self.home_dir / "public_inbox.jsonl"
        self._lock_fd: int | None = None
        self._owns_lock = False
        self._lock_token: str | None = None
        self.conn: sqlite3.Connection | None = None

    def exists_db(self) -> bool:
        return self.db_path.is_file() and self.db_path.stat().st_size > 0

    def acquire_lock(self) -> None:
        if self._owns_lock:
            raise RuntimeError("already_holds_lock")
        self.home_dir.mkdir(parents=True, exist_ok=True)
        token = secrets.token_hex(16)
        try:
            fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise RuntimeError(f"存档已被锁定或上次未正常释放：{self.lock_path}")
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
                if f"token={token}" in self.lock_path.read_text(encoding="ascii", errors="ignore"):
                    self.lock_path.unlink()
            except OSError:
                pass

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
            CREATE TABLE IF NOT EXISTS timeline (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                utc TEXT NOT NULL,
                event_kind TEXT NOT NULL,
                decision_source TEXT NOT NULL,
                status TEXT NOT NULL,
                detail_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS utterances (
                gen_seq INTEGER PRIMARY KEY,
                started_utc TEXT NOT NULL,
                finished_utc TEXT NOT NULL,
                decision_source TEXT NOT NULL,
                sampling_mode TEXT NOT NULL,
                finish_reason TEXT NOT NULL,
                resumed_from_pause INTEGER NOT NULL,
                prefix_len_tokens INTEGER NOT NULL,
                output_token_ids_json TEXT NOT NULL,
                raw_output_text TEXT NOT NULL,
                private_text TEXT NOT NULL,
                channel_status TEXT NOT NULL,
                channel_reason TEXT NOT NULL,
                writeback_count INTEGER NOT NULL,
                elapsed_sec REAL NOT NULL,
                hook_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS context_archive (
                arch_id INTEGER PRIMARY KEY AUTOINCREMENT,
                utc TEXT NOT NULL,
                reason TEXT NOT NULL,
                lossless INTEGER NOT NULL,
                dropped_tokens_count INTEGER NOT NULL,
                token_ids_json TEXT NOT NULL,
                decoded_text TEXT NOT NULL,
                retained_tokens_count INTEGER NOT NULL
            );
            """
        )
        ensure_open_world_schema(self.conn)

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
        snn_arrays: dict[str, np.ndarray],
        assoc_arrays: dict[str, np.ndarray],
        decode_rng_state: dict[str, Any],
        noise_rng_state: dict[str, Any],
    ) -> dict[str, Any]:
        if is_formal and (backend_kind.startswith("dev_") or backend_kind.startswith("test_")):
            raise ValueError("开发或测试后端不能标为正式个体")
        if self.db_path.exists():
            raise FileExistsError(f"拒绝覆盖已存在存档：{self.db_path}")
        self.acquire_lock()
        try:
            self.conn = sqlite3.connect(str(self.db_path), isolation_level=None)
            self.conn.row_factory = sqlite3.Row
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=FULL")
            self._ensure_schema()
            self.control_dir.mkdir(parents=True, exist_ok=True)
            self.inbox_events_dir.mkdir(parents=True, exist_ok=True)
            now = utc_now()
            canon_id = canonical_identity(identity)
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                self._set_meta("free_schema_version", str(FREE_SCHEMA_VERSION))
                self._set_meta("run_id", run_id)
                self._set_meta("backend_kind", backend_kind)
                self._set_meta("is_formal", "1" if is_formal else "0")
                self._set_meta("identity_json", json.dumps(canon_id, ensure_ascii=False, sort_keys=True))
                self._set_meta("identity_sha256", canonical_sha256(canon_id))
                self._set_meta("config_json", json.dumps(config, ensure_ascii=False, sort_keys=True))
                self._set_meta("config_sha256", canonical_sha256(config))
                self._set_meta("run_state", "clean_idle")
                self._set_meta("next_gen_seq", "0")
                self._set_meta("total_tokens_perceived", "0")
                self._set_meta("total_tokens_generated", "0")
                self._set_meta("total_context_rollovers", "0")
                self._set_meta("total_wall_sec", "0.0")
                self._set_meta("active_context_token_ids_json", "[]")
                self._set_meta("pending_generation_json", "")
                self._set_meta("snn_arrays_blob", value_blob=_pack_npz(snn_arrays))
                self._set_meta("assoc_arrays_blob", value_blob=_pack_npz(assoc_arrays))
                self._set_meta("decode_rng_state_json", json.dumps(decode_rng_state, sort_keys=True))
                self._set_meta("noise_rng_state_json", json.dumps(noise_rng_state, sort_keys=True))
                self._set_meta("created_utc", now)
                self._set_meta("updated_utc", now)
                self.conn.execute("COMMIT")
            except Exception:
                self.conn.execute("ROLLBACK")
                raise
            return self.load_state()
        except Exception:
            self.close()
            raise

    def open_for_resume(
        self,
        *,
        expected_backend_kind: str,
        expected_is_formal: bool,
        expected_identity: dict[str, Any],
        expected_config: dict[str, Any],
    ) -> dict[str, Any]:
        if not self.exists_db():
            raise FileNotFoundError(f"未找到可恢复存档：{self.db_path}")
        self.acquire_lock()
        try:
            con = sqlite3.connect(str(self.db_path), isolation_level=None)
            con.row_factory = sqlite3.Row
            chk = con.execute("PRAGMA integrity_check").fetchone()[0]
            if chk != "ok":
                con.close()
                raise RuntimeError(f"数据库完整性失败：{chk}")
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=FULL")
            self.conn = con
            st = self.load_state()
            if st["backend_kind"] != str(expected_backend_kind):
                raise RuntimeError(f"后端不符：{st['backend_kind']} != {expected_backend_kind}")
            if st["is_formal"] != bool(expected_is_formal):
                raise RuntimeError("正式/开发标记不符")
            if st["identity_sha256"] != canonical_sha256(canonical_identity(expected_identity)):
                raise RuntimeError("模型身份或权重摘要不符，拒绝恢复")
            if st["config_sha256"] != canonical_sha256(expected_config):
                raise RuntimeError("配置摘要不符，拒绝恢复")
            if st["run_state"] == "failed_halted":
                raise RuntimeError("存档处于故障停机状态（failed_halted），拒绝自动恢复")
            return st
        except Exception:
            self.close()
            raise

    def load_state(self) -> dict[str, Any]:
        assert self.conn is not None
        rows = self.conn.execute("SELECT key, value_text, value_blob FROM meta").fetchall()
        meta = {r["key"]: r["value_text"] for r in rows if r["value_text"] is not None}
        blobs = {r["key"]: r["value_blob"] for r in rows if r["value_blob"] is not None}
        if meta.get("free_schema_version") != str(FREE_SCHEMA_VERSION):
            raise RuntimeError(f"不支持的 free_schema_version：{meta.get('free_schema_version')}")
        pg = meta.get("pending_generation_json", "")
        return {
            "run_id": meta["run_id"],
            "backend_kind": meta["backend_kind"],
            "is_formal": meta["is_formal"] == "1",
            "identity_sha256": meta["identity_sha256"],
            "config_sha256": meta["config_sha256"],
            "config": json.loads(meta["config_json"]),
            "run_state": meta["run_state"],
            "next_gen_seq": int(meta["next_gen_seq"]),
            "total_tokens_perceived": int(meta["total_tokens_perceived"]),
            "total_tokens_generated": int(meta["total_tokens_generated"]),
            "total_context_rollovers": int(meta["total_context_rollovers"]),
            "total_wall_sec": float(meta["total_wall_sec"]),
            "active_context_token_ids": json.loads(meta["active_context_token_ids_json"]),
            "pending_generation": json.loads(pg) if pg else None,
            "snn_arrays": _unpack_npz(blobs["snn_arrays_blob"]),
            "assoc_arrays": _unpack_npz(blobs["assoc_arrays_blob"]),
            "decode_rng_state": json.loads(meta["decode_rng_state_json"]),
            "noise_rng_state": json.loads(meta["noise_rng_state_json"]),
            "updated_utc": meta["updated_utc"],
        }

    def save_checkpoint(
        self,
        *,
        run_state: str,
        next_gen_seq: int,
        total_tokens_perceived: int,
        total_tokens_generated: int,
        total_context_rollovers: int,
        total_wall_sec: float,
        active_context_token_ids: list[int],
        pending_generation: dict[str, Any] | None,
        snn_arrays: dict[str, np.ndarray],
        assoc_arrays: dict[str, np.ndarray],
        decode_rng_state: dict[str, Any],
        noise_rng_state: dict[str, Any],
        timeline_entry: tuple[str, str, str, dict[str, Any]] | None = None,
        utterance_row: tuple[Any, ...] | None = None,
        archive_row: tuple[Any, ...] | None = None,
    ) -> None:
        assert self.conn is not None
        now = utc_now()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            self._set_meta("run_state", run_state)
            self._set_meta("next_gen_seq", str(int(next_gen_seq)))
            self._set_meta("total_tokens_perceived", str(int(total_tokens_perceived)))
            self._set_meta("total_tokens_generated", str(int(total_tokens_generated)))
            self._set_meta("total_context_rollovers", str(int(total_context_rollovers)))
            self._set_meta("total_wall_sec", str(float(total_wall_sec)))
            self._set_meta("active_context_token_ids_json", json.dumps(active_context_token_ids))
            self._set_meta("pending_generation_json", "" if pending_generation is None else json.dumps(pending_generation, ensure_ascii=False))
            self._set_meta("snn_arrays_blob", value_blob=_pack_npz(snn_arrays))
            self._set_meta("assoc_arrays_blob", value_blob=_pack_npz(assoc_arrays))
            self._set_meta("decode_rng_state_json", json.dumps(decode_rng_state, sort_keys=True))
            self._set_meta("noise_rng_state_json", json.dumps(noise_rng_state, sort_keys=True))
            self._set_meta("updated_utc", now)
            if archive_row is not None:
                self.conn.execute(
                    "INSERT INTO context_archive(utc, reason, lossless, dropped_tokens_count, token_ids_json, decoded_text, retained_tokens_count) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?)",
                    (now, *archive_row),
                )
            if utterance_row is not None:
                self.conn.execute(
                    "INSERT INTO utterances(gen_seq, started_utc, finished_utc, decision_source, sampling_mode, "
                    "finish_reason, resumed_from_pause, prefix_len_tokens, output_token_ids_json, raw_output_text, "
                    "private_text, channel_status, channel_reason, writeback_count, elapsed_sec, hook_json) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    utterance_row,
                )
            if timeline_entry is not None:
                ek, ds, st_s, detail = timeline_entry
                self.conn.execute(
                    "INSERT INTO timeline(utc, event_kind, decision_source, status, detail_json) VALUES(?, ?, ?, ?, ?)",
                    (now, ek, ds, st_s, json.dumps(detail, ensure_ascii=False)),
                )
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def backup_to(self, dst_db: Path) -> Path:
        assert self.conn is not None
        dst = Path(dst_db).expanduser().resolve()
        dst.parent.mkdir(parents=True, exist_ok=True)
        dcon = sqlite3.connect(str(dst))
        try:
            self.conn.backup(dcon)
        finally:
            dcon.close()
        return dst


def read_free_status_readonly(home_dir: str | Path) -> dict[str, Any]:
    home = Path(home_dir).expanduser().resolve()
    db = home / "free_life.sqlite3"
    if not db.is_file():
        raise FileNotFoundError(f"未找到存档：{db}")
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        meta = {r["key"]: r["value_text"] for r in con.execute("SELECT key, value_text FROM meta WHERE value_text IS NOT NULL").fetchall()}
        utt_cnt = int(con.execute("SELECT COUNT(*) FROM utterances").fetchone()[0])
        tl_cnt = int(con.execute("SELECT COUNT(*) FROM timeline").fetchone()[0])
        arch_cnt = int(con.execute("SELECT COUNT(*) FROM context_archive").fetchone()[0])
        entries_cnt = int(con.execute("SELECT COUNT(*) FROM entries WHERE state='active'").fetchone()[0])
        inbox_cnt = int(con.execute("SELECT COUNT(*) FROM public_inbox").fetchone()[0])
        sub_cnt = int(con.execute("SELECT COUNT(*) FROM submissions").fetchone()[0])
        recent_tl = [dict(r) for r in con.execute("SELECT seq, utc, event_kind, decision_source, status FROM timeline ORDER BY seq DESC LIMIT 8").fetchall()]
    finally:
        con.close()
    cfg = json.loads(meta["config_json"])
    return {
        "free_schema_version": int(meta["free_schema_version"]),
        "run_id": meta["run_id"],
        "backend_kind": meta["backend_kind"],
        "is_formal": meta["is_formal"] == "1",
        "run_state": meta["run_state"],
        "lock_present": (home / "free_life.lock").exists(),
        "pause_flag": (home / "control" / "pause.flag").exists(),
        "stop_flag": (home / "control" / "stop.flag").exists(),
        "sampling_mode": cfg["sampling_mode"],
        "next_gen_seq": int(meta["next_gen_seq"]),
        "utterances_completed": utt_cnt,
        "has_pending_generation": bool(meta.get("pending_generation_json")),
        "active_context_tokens": len(json.loads(meta["active_context_token_ids_json"])),
        "model_max_ctx": int(cfg["model_max_ctx"]),
        "total_tokens_perceived": int(meta["total_tokens_perceived"]),
        "total_tokens_generated": int(meta["total_tokens_generated"]),
        "total_context_rollovers": int(meta["total_context_rollovers"]),
        "total_wall_sec": round(float(meta["total_wall_sec"]), 2),
        "active_entries": entries_cnt,
        "public_inbox_messages": inbox_cnt,
        "submissions_logged": sub_cnt,
        "context_archives": arch_cnt,
        "timeline_events": tl_cnt,
        "recent_timeline": list(reversed(recent_tl)),
        "call_budget_enabled": False,
        "token_cap_enabled": False,
        "public_auto_mirror": False,
        "channel_note": "独立封闭尾帧通道仅在 EOS 完整结束时校验；私下文字绝不自动公开",
    }


def forward_tokens_chunked(
    backend: Any,
    token_ids: list[int],
    *,
    past_kv: Any = None,
    chunk_size: int = 256,
    on_token_hidden: Callable[[np.ndarray, int], None] | None = None,
    mod_v_read: np.ndarray | None = None,
    mod_nbar: float = 0.0,
) -> tuple[Any, np.ndarray, dict[str, Any]]:
    """Forward an arbitrarily long token sequence strictly in order using exact KV continuity.

    Never truncates. Returns (new_past_kv, last_logits_f32_np, hook_info).
    When `mod_v_read` is given, fuses gently at the VERY LAST position of the final chunk only.
    """
    if not token_ids:
        raise ValueError("token_ids must be non-empty")
    torch = backend.torch
    cs = max(1, int(chunk_size))
    total = len(token_ids)
    hook_info = {
        "mod_hook_calls": 0,
        "dtype": "",
        "h0_norm": 0.0,
        "v_norm": 0.0,
        "alpha": 0.0,
        "effective_delta_norm": 0.0,
        "changed_values": 0,
    }
    v_np = None if mod_v_read is None else np.asarray(mod_v_read, dtype=np.float64).reshape(-1)
    v_norm = 0.0 if v_np is None else float(np.linalg.norm(v_np))
    mod_active = v_np is not None and v_norm > 1e-12
    cur_kv = past_kv
    last_logits = None
    pos_cursor = 0

    for start in range(0, total, cs):
        chunk = token_ids[start : start + cs]
        is_last_chunk = (start + len(chunk)) >= total
        cap_buf: list[np.ndarray] = []

        def _hook(_m: Any, _inp: Any, out: Any) -> Any:
            is_tup = isinstance(out, tuple)
            h = out[0] if is_tup else out
            if not hook_info["dtype"]:
                hook_info["dtype"] = str(h.dtype)
            if on_token_hidden is not None:
                cap_buf.append(h[0, :, :].detach().to(torch.float64).cpu().numpy())
            if mod_active and is_last_chunk:
                hook_info["mod_hook_calls"] += 1
                orig_pos = h[0, -1, :]
                orig_f = orig_pos.detach().to(torch.float32)
                h0_norm = float(torch.linalg.norm(orig_f).item())
                hook_info["h0_norm"] = h0_norm
                hook_info["v_norm"] = v_norm
                if h0_norm > 1e-12 and v_norm > 1e-12:
                    alpha = compute_fusion_alpha(v_norm, mod_nbar)
                    hook_info["alpha"] = alpha
                    v_t = torch.from_numpy(v_np / v_norm).to(device=h.device, dtype=torch.float32)
                    fused = (1.0 - alpha) * orig_f + alpha * h0_norm * v_t
                    new_pos = fused.to(h.dtype)
                    eff = new_pos.to(torch.float32) - orig_f
                    hook_info["effective_delta_norm"] = float(torch.linalg.norm(eff).item())
                    hook_info["changed_values"] = int(torch.count_nonzero(new_pos != orig_pos).item())
                    new_h = h.clone()
                    new_h[0, -1, :] = new_pos
                    return (new_h,) + out[1:] if is_tup else new_h
            return out

        handle = backend.layers[backend.layer_index].register_forward_hook(_hook)
        try:
            with torch.inference_mode():
                t_in = torch.tensor([chunk], dtype=torch.long, device=backend.device)
                out = backend.model(input_ids=t_in, past_key_values=cur_kv, use_cache=True)
                cur_kv = out.past_key_values
                if is_last_chunk:
                    last_logits = out.logits[0, -1, :].to(torch.float32).cpu().numpy()
        finally:
            handle.remove()

        if on_token_hidden is not None:
            if len(cap_buf) != 1 or cap_buf[0].shape[0] != len(chunk):
                raise RuntimeError(f"Chunk hidden capture mismatch at start={start}")
            h_seq = cap_buf[0]
            for i in range(len(chunk)):
                on_token_hidden(h_seq[i], pos_cursor + i)
        pos_cursor += len(chunk)

    assert last_logits is not None
    return cur_kv, last_logits, hook_info


class FreeLifeRunner:
    """Continuous living open-ended individual preserving live KV, evolved RNG, SNN, Assoc, and open medium."""

    def __init__(self, store: FreeLifeStore, backend: Any, proto: Any, maps: Any, state: dict[str, Any]) -> None:
        self.store = store
        self.backend = backend
        self.proto = proto
        self.maps = maps
        self.cfg = state["config"]
        self.run_id = state["run_id"]
        self.run_state = state["run_state"]
        self.next_gen_seq = int(state["next_gen_seq"])
        self.total_tokens_perceived = int(state["total_tokens_perceived"])
        self.total_tokens_generated = int(state["total_tokens_generated"])
        self.total_context_rollovers = int(state["total_context_rollovers"])
        self.total_wall_sec = float(state["total_wall_sec"])
        self.active_context_ids: list[int] = [int(x) for x in state["active_context_token_ids"]]
        self.pending_gen: dict[str, Any] | None = state["pending_generation"]

        self.snn = _snn_from_arrays(proto.snn, proto.seeds.snn_init, state["snn_arrays"])
        self.assoc = _assoc_from_arrays(state["assoc_arrays"])

        bg_d = np.random.PCG64()
        bg_d.state = state["decode_rng_state"]
        self.decode_rng = np.random.Generator(bg_d)

        bg_n = np.random.PCG64()
        bg_n.state = state["noise_rng_state"]
        self.noise_rng = np.random.Generator(bg_n)

        self.past_kv: Any = None
        self.last_logits: np.ndarray | None = None
        self._stop_set = set(int(x) for x in backend.stop_token_ids)
        self._model_max_ctx = int(self.cfg["model_max_ctx"])
        self._chunk_size = int(self.cfg["chunk_size"])
        self._last_perc_spikes = 0

        if self.active_context_ids:
            self._rebuild_kv_exact()

    def _rebuild_kv_exact(self) -> None:
        """Rebuild exact live KV cache from saved chronological token IDs (no re-tokenization!)."""
        self.past_kv, self.last_logits, _ = forward_tokens_chunked(
            self.backend,
            self.active_context_ids,
            past_kv=None,
            chunk_size=self._chunk_size,
            on_token_hidden=None,
        )

    def _ensure_capacity_for(self, incoming_count: int) -> bool:
        """Ensure `len(active_context_ids) + incoming_count <= model_max_ctx`.

        Returns True if ready; False (and sets failed_halted) if a single incoming unit alone
        exceeds the architecture's real context limit (NEVER silently drops tail!).
        """
        if incoming_count > self._model_max_ctx:
            self.run_state = "failed_halted"
            self._checkpoint(
                timeline_entry=(
                    "context_limit",
                    "machine_max_ctx",
                    "context_input_exceeds_model_max",
                    {"incoming_tokens": incoming_count, "model_max_ctx": self._model_max_ctx},
                )
            )
            return False

        needed = len(self.active_context_ids) + incoming_count - self._model_max_ctx
        if needed <= 0:
            return True

        # Honest lossy rolling archival: archive earliest prefix, retain ALL new input tokens intact!
        drop_n = min(len(self.active_context_ids), max(needed, len(self.active_context_ids) // 4))
        dropped = self.active_context_ids[:drop_n]
        retained = self.active_context_ids[drop_n:]
        dropped_txt = self.backend.decode_tokens(dropped)
        self.active_context_ids = retained
        self.total_context_rollovers += 1
        if retained:
            self._rebuild_kv_exact()
        else:
            self.past_kv = None
            self.last_logits = None
        self._checkpoint(
            archive_row=("context_window_rollover", 0, len(dropped), json.dumps(dropped), dropped_txt, len(retained)),
            timeline_entry=(
                "context_rollover",
                "machine_max_ctx",
                "rolling_window_lossy_prefix_archived",
                {
                    "dropped_tokens": len(dropped),
                    "retained_tokens": len(retained),
                    "incoming_tokens": incoming_count,
                    "lossless": False,
                },
            ),
        )
        return True

    def _checkpoint(
        self,
        *,
        timeline_entry: tuple[str, str, str, dict[str, Any]] | None = None,
        utterance_row: tuple[Any, ...] | None = None,
        archive_row: tuple[Any, ...] | None = None,
    ) -> None:
        self.store.save_checkpoint(
            run_state=self.run_state,
            next_gen_seq=self.next_gen_seq,
            total_tokens_perceived=self.total_tokens_perceived,
            total_tokens_generated=self.total_tokens_generated,
            total_context_rollovers=self.total_context_rollovers,
            total_wall_sec=self.total_wall_sec,
            active_context_token_ids=self.active_context_ids,
            pending_generation=self.pending_gen,
            snn_arrays=self.snn.state_arrays(),
            assoc_arrays=_assoc_to_arrays(self.assoc),
            decode_rng_state=self.decode_rng.bit_generator.state,
            noise_rng_state=self.noise_rng.bit_generator.state,
            timeline_entry=timeline_entry,
            utterance_row=utterance_row,
            archive_row=archive_row,
        )

    def _check_external_signal(self, deadline_mono: float | None) -> str | None:
        if self.store.stop_flag.exists():
            return "stopped_by_user"
        if self.store.pause_flag.exists():
            return "paused_by_user"
        if deadline_mono is not None and time.monotonic() >= deadline_mono:
            return "machine_wall_limit"
        return None

    def perceive_external_text(self, text: str, *, label: str = "external_event") -> dict[str, Any]:
        """Losslessly chunk-perceive one complete objective text into live KV, SNN, and Assoc."""
        ids = self.backend.tokenize_raw(text)
        if not ids:
            self._checkpoint(timeline_entry=("perception_empty", label, "skipped_empty", {"chars": len(text)}))
            return {"ok": True, "tokens": 0, "spikes": 0}
        if not self._ensure_capacity_for(len(ids)):
            return {"ok": False, "tokens": len(ids), "reason": "context_input_exceeds_model_max"}

        t0 = time.monotonic()
        acc = CenteredEpisodeAccumulator(self.snn.cfg.n_neurons, self.backend.hidden_size)
        spikes = 0

        def _on_h(h: np.ndarray, _pos: int) -> None:
            nonlocal spikes
            u = project_hidden(h, self.maps)
            rr = self.snn.step(u=u, noise=None, plastic=True)
            spikes += int(rr.spike_count)
            acc.add(h, self.snn, rr.spike_count)

        mod_v = None
        if self.cfg["enable_layer18_mod"]:
            mod_v, _s = read_centered_delta(self.assoc.m_mat, self.snn)

        self.past_kv, self.last_logits, hook_info = forward_tokens_chunked(
            self.backend,
            ids,
            past_kv=self.past_kv,
            chunk_size=self._chunk_size,
            on_token_hidden=_on_h,
            mod_v_read=mod_v,
            mod_nbar=self.assoc.nbar,
        )
        a_raw, hbar = acc.finalize_raw()
        self.assoc, wm = write_centered_delta(self.assoc, a_raw, hbar)
        self.active_context_ids.extend(ids)
        self.total_tokens_perceived += len(ids)
        self.total_wall_sec += time.monotonic() - t0
        self._last_perc_spikes = spikes
        self.run_state = "clean_idle"
        self._checkpoint(
            timeline_entry=(
                "perception",
                label,
                "perceived_full",
                {
                    "tokens": len(ids),
                    "spikes": spikes,
                    "assoc_wrote": bool(wm.get("wrote", False)),
                    "active_ctx_tokens": len(self.active_context_ids),
                    "hook": hook_info,
                    "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
                    "text_preview": text,
                },
            )
        )
        return {"ok": True, "tokens": len(ids), "spikes": spikes, "hook": hook_info}

    def step_quiet_noise(self, steps: int = 1) -> dict[str, Any]:
        """Content-free background SNN evolution; zero text, zero KV touch, zero forced calls."""
        total_spikes = 0
        fired = False
        fired_at = None
        sigma = float(self.cfg["noise_sigma"])
        for i in range(1, max(1, int(steps)) + 1):
            self.assoc.decay_silent(0.999)
            noise = self.noise_rng.normal(0.0, sigma, size=self.snn.cfg.n_neurons) if sigma > 0.0 else None
            res = self.snn.step(u=None, noise=noise, plastic=True)
            total_spikes += int(res.spike_count)
            if res.event:
                fired = True
                fired_at = i
                break
        if not fired:
            self._checkpoint(
                timeline_entry=(
                    "quiet_interval",
                    "quiet_no_call",
                    "no_spike_no_call",
                    {"steps_run": int(steps), "spikes": total_spikes},
                )
            )
        return {"fired": fired, "fired_at_step": fired_at, "steps_run": fired_at or int(steps), "spikes": total_spikes}

    def generate_until_eos_or_boundary(
        self,
        *,
        decision_source: str,
        deadline_mono: float | None = None,
        external_interrupt_cb: Callable[[int], str | None] | None = None,
        eval_submission_channel: bool = True,
    ) -> dict[str, Any]:
        """Continue seamlessly in live KV until native EOS or real pause/stop/machine boundary.

        If `self.pending_gen` is already populated (resumed after mid-generation pause!),
        continues that exact generation seamlessly with saved KV, RNG, SNN, and Assoc.
        """
        if self.last_logits is None:
            self._checkpoint(
                timeline_entry=("skip_empty_ctx", decision_source, "cannot_generate_empty_context", {})
            )
            return {"status": "skipped_empty_context", "finish_reason": "no_context", "output_token_ids": []}

        t0 = time.monotonic()
        resumed = self.pending_gen is not None
        if resumed:
            pg = self.pending_gen
            gen_seq = int(pg["gen_seq"])
            started_utc = str(pg["started_utc"])
            eff_source = str(pg["decision_source"])
            prefix_len = int(pg["prefix_len_tokens"])
            gen_ids: list[int] = [int(x) for x in pg["emitted_token_ids"]]
            prior_elapsed = float(pg.get("elapsed_sec", 0.0))
            hook_meta = dict(pg.get("hook", {}))
            if pg.get("acc_sum_raw_phi") is not None:
                acc_g = CenteredEpisodeAccumulator(self.snn.cfg.n_neurons, self.backend.hidden_size)
                acc_g.sum_raw_phi = np.asarray(pg["acc_sum_raw_phi"], dtype=np.float64)
                acc_g.sum_h = np.asarray(pg["acc_sum_h"], dtype=np.float64)
                acc_g.count = int(pg["acc_count"])
                acc_g.spikes = int(pg["acc_spikes"])
            else:
                acc_g = CenteredEpisodeAccumulator(self.snn.cfg.n_neurons, self.backend.hidden_size)
        else:
            gen_seq = self.next_gen_seq
            started_utc = utc_now()
            eff_source = decision_source
            prefix_len = len(self.active_context_ids)
            gen_ids = []
            prior_elapsed = 0.0
            hook_meta = {"mod_hook_calls": 0, "resumed": False}
            acc_g = CenteredEpisodeAccumulator(self.snn.cfg.n_neurons, self.backend.hidden_size)

        temp = float(self.cfg["temperature"])
        top_p = float(self.cfg["top_p"])
        rep_pen = float(self.cfg["repetition_penalty"])
        keep_eos = bool(self.cfg["keep_eos_in_context"])
        finish_reason = "eos"
        rolled_over_mid_gen = False

        def _persist_pending(reason: str) -> dict[str, Any]:
            elapsed = prior_elapsed + (time.monotonic() - t0)
            self.total_wall_sec += time.monotonic() - t0
            self.pending_gen = {
                "gen_seq": gen_seq,
                "started_utc": started_utc,
                "decision_source": eff_source,
                "prefix_len_tokens": prefix_len,
                "emitted_token_ids": gen_ids,
                "elapsed_sec": elapsed,
                "pause_reason": reason,
                "hook": hook_meta,
                "acc_sum_raw_phi": acc_g.sum_raw_phi.tolist(),
                "acc_sum_h": acc_g.sum_h.tolist(),
                "acc_count": acc_g.count,
                "acc_spikes": acc_g.spikes,
            }
            self.run_state = reason
            self._checkpoint(
                timeline_entry=(
                    "generation_paused",
                    eff_source,
                    reason,
                    {
                        "gen_seq": gen_seq,
                        "tokens_emitted_so_far": len(gen_ids),
                        "active_ctx_tokens": len(self.active_context_ids),
                        "resumed_from_pause": resumed,
                    },
                )
            )
            return {
                "gen_seq": gen_seq,
                "status": reason,
                "finish_reason": reason,
                "decision_source": eff_source,
                "resumed_from_pause": resumed,
                "output_token_ids": list(gen_ids),
                "output_text": self.backend.decode_tokens(gen_ids),
                "writeback_count": acc_g.count,
                "rolled_over_mid_gen": rolled_over_mid_gen,
            }

        try:
            while True:
                sig = self._check_external_signal(deadline_mono)
                if sig is None and external_interrupt_cb is not None:
                    sig = external_interrupt_cb(len(gen_ids))
                if sig is not None:
                    return _persist_pending(sig)

                # Reserve room for 1 token honestly (rollover archives prefix without dropping new token!).
                if len(self.active_context_ids) + 1 > self._model_max_ctx:
                    rolled_over_mid_gen = True
                    ok_cap = self._ensure_capacity_for(1)
                    if not ok_cap:
                        return _persist_pending("context_input_exceeds_model_max")

                assert self.last_logits is not None
                prev_for_rep = self.active_context_ids if rep_pen != 1.0 else ()
                tok = int(
                    sample_next_token(
                        self.last_logits,
                        previous_token_ids=prev_for_rep,
                        temperature=temp,
                        top_p=top_p,
                        repetition_penalty=rep_pen,
                        rng=self.decode_rng,
                    )
                )
                if tok in self._stop_set:
                    finish_reason = "eos"
                    if keep_eos:
                        self.past_kv, self.last_logits, _ = forward_tokens_chunked(
                            self.backend, [tok], past_kv=self.past_kv, chunk_size=1, on_token_hidden=None
                        )
                        self.active_context_ids.append(tok)
                    break

                # Forward the newly generated non-EOS token in-context & write back its real hidden!
                def _on_gen_h(h: np.ndarray, _pos: int) -> None:
                    u = project_hidden(h, self.maps)
                    rr = self.snn.step(u=u, noise=None, plastic=True)
                    acc_g.add(h, self.snn, rr.spike_count)

                self.past_kv, self.last_logits, step_hook = forward_tokens_chunked(
                    self.backend, [tok], past_kv=self.past_kv, chunk_size=1, on_token_hidden=_on_gen_h
                )
                if not hook_meta.get("dtype") and step_hook.get("dtype"):
                    hook_meta["dtype"] = step_hook["dtype"]
                gen_ids.append(tok)
                self.active_context_ids.append(tok)
                self.total_tokens_generated += 1

        except KeyboardInterrupt:
            return _persist_pending("paused_by_user")
        except Exception as exc:
            elapsed = prior_elapsed + (time.monotonic() - t0)
            self.total_wall_sec += time.monotonic() - t0
            self.run_state = "failed_halted"
            self._checkpoint(
                timeline_entry=(
                    "generation_error",
                    eff_source,
                    "failed_halted",
                    {"gen_seq": gen_seq, "error": f"{type(exc).__name__}: {exc}", "tokens_before_error": len(gen_ids)},
                )
            )
            raise

        # Finalize associative writeback once per generated utterance (if non-empty).
        if acc_g.count > 0:
            ag_raw, hbar_g = acc_g.finalize_raw()
            self.assoc, _wm_g = write_centered_delta(self.assoc, ag_raw, hbar_g)

        raw_out = self.backend.decode_tokens(gen_ids)
        elapsed = prior_elapsed + (time.monotonic() - t0)
        self.total_wall_sec += time.monotonic() - t0

        # Evaluate strictly anchored independent submission channel (NEVER scans prose!).
        if eval_submission_channel:
            ch = parse_independent_submission_channel(raw_out, finish_reason=finish_reason)
            sub_result = None
            if ch["status"] == "envelope_valid" and ch["envelope"] is not None:
                idem = f"{self.run_id}:gen{gen_seq}:{hashlib.sha256((ch['envelope_raw'] or '').encode('utf-8')).hexdigest()[:16]}"
                assert self.store.conn is not None
                sub_result = apply_submission_atomic(
                    self.store.conn,
                    ch["envelope"],
                    origin="subject_submitted",
                    idempotency_key=idem,
                    source_gen_seq=gen_seq,
                    inbox_mirror_path=self.store.inbox_mirror_path,
                )
                ch_status = "submitted_accepted" if sub_result["accepted"] else "submitted_rejected"
                ch_reason = sub_result["reason"]
            else:
                ch_status = ch["status"]
                ch_reason = ch["reason"]
            private_text = ch["private_text"]
        else:
            ch_status = "channel_disabled"
            ch_reason = "eval_submission_channel=False"
            private_text = raw_out
            sub_result = None

        self.pending_gen = None
        self.next_gen_seq = gen_seq + 1
        self.run_state = "clean_idle"
        finished_utc = utc_now()
        hook_meta["writeback_count"] = acc_g.count
        hook_meta["rolled_over_mid_gen"] = rolled_over_mid_gen
        hook_meta["channel_reachable_by_open_base_9b"] = bool(ch_status in ("submitted_accepted", "submitted_rejected"))

        self._checkpoint(
            utterance_row=(
                gen_seq,
                started_utc,
                finished_utc,
                eff_source,
                str(self.cfg["sampling_mode"]),
                finish_reason,
                1 if resumed else 0,
                prefix_len,
                json.dumps(gen_ids),
                raw_out,
                private_text,
                ch_status,
                ch_reason,
                acc_g.count,
                elapsed,
                json.dumps(hook_meta, ensure_ascii=False),
            ),
            timeline_entry=(
                "utterance_completed",
                eff_source,
                finish_reason,
                {
                    "gen_seq": gen_seq,
                    "tokens": len(gen_ids),
                    "writeback_count": acc_g.count,
                    "channel_status": ch_status,
                    "channel_reason": ch_reason,
                    "resumed_from_pause": resumed,
                    "active_ctx_tokens": len(self.active_context_ids),
                    "rolled_over_mid_gen": rolled_over_mid_gen,
                    "submission_result": sub_result,
                },
            ),
        )
        return {
            "gen_seq": gen_seq,
            "status": "direct_eos" if len(gen_ids) == 0 else "completed_eos",
            "finish_reason": finish_reason,
            "decision_source": eff_source,
            "resumed_from_pause": resumed,
            "output_token_ids": gen_ids,
            "output_text": raw_out,
            "private_text": private_text,
            "channel_status": ch_status,
            "channel_reason": ch_reason,
            "submission_result": sub_result,
            "writeback_count": acc_g.count,
            "elapsed_sec": elapsed,
            "rolled_over_mid_gen": rolled_over_mid_gen,
        }
