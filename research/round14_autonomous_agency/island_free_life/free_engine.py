"""Continuous free-life runtime (schema v2) with:
- Persistent per-event queue (`external_events`) with chunk-level cursor resume (zero lost/dup events).
- Oversized single-event rolling chunk perception (NEVER halts or silently clips event tails).
- Exact layer-18 modulation replay (`modulation_events`) so pause/resume in a separate OS process
  reproduces `past_kv`, `last_logits`, RNG, SNN, Assoc, and tokens without drift.
- Non-forced `activity_modulated_opportunity_v1` gate (allows `perceived_no_call` AND non-spike
  quiet/post-event opportunities driven by prior residual/memory state; zero words/timers/rewards).
- Complete separation between private natural text and out-of-band `AuthorizedSubmissionPort`
  (private prose is NEVER scanned or executed as actions; Base outputs stay `private_only`).
- Real world delta re-entry (`world_deltas` -> `external_events` at most once).
- Zero private prose printed in status or default progress output.
"""
from __future__ import annotations

import ctypes
import hashlib
import io
import json
import math
import os
from pathlib import Path
import secrets
import socket
import sqlite3
import sys
import time
from typing import Any, Callable

import numpy as np

HERE = Path(__file__).resolve().parent
R14_ROOT = HERE.parent
ST_ROOT = R14_ROOT / "island_scene_trace"
SNN_ROOT = R14_ROOT / "snn_reentry"
for _p in (str(HERE), str(R14_ROOT), str(ST_ROOT), str(SNN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from open_world import (  # type: ignore
    AuthorizedSubmissionPort,
    ensure_open_world_schema,
    list_undelivered_world_deltas,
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
from yi9b_guard import (  # type: ignore
    LOAD_ATTESTATION_SCHEMA_LEGACY_V1,
    LOAD_ATTESTATION_SCHEMA_V2,
    RUN_GENESIS_SCHEMA_V2,
    compute_run_genesis_binding_sha256,
    verify_run_genesis_chain,
)

FREE_SCHEMA_VERSION = 2
SAMPLING_NATIVE = "native_eos_only"
SAMPLING_LEGACY_CTRL = "legacy_sampling_control"
ENTRY_POLICY_MODULATED = "activity_modulated_opportunity_v1"
TRANSIENT_ID_KEYS = frozenset({
    "load_elapsed_sec",
    "cuda_allocated_after_load_mb",
    "cuda_max_alloc_mb",
    "cuda_alloc_mb",
    "cuda_memory_allocated_mb",
    "cuda_max_memory_allocated_mb",
    "cuda_telemetry",
    "load_instance_id",
    "loaded_utc",
    "load_pid",
})

SAMPLING_PRESETS = {
    SAMPLING_NATIVE: {"temperature": 1.0, "top_p": 1.0, "repetition_penalty": 1.0},
    SAMPLING_LEGACY_CTRL: {"temperature": 0.8, "top_p": 0.9, "repetition_penalty": 1.05},
}

# Fixed scheduler hazard constants (transparent physical scheduler — NOT individual agency/reward!).
GATE_EVENT_P_CAP = 0.65
GATE_QUIET_P_CAP = 0.08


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


def make_free_config(
    *,
    backend_kind: str,
    sampling_mode: str,
    model_max_ctx: int,
    chunk_size: int,
    layer_index: int,
    proto: Any,
    maps: Any,
    enable_layer18_mod: bool = True,
    entry_policy: str = ENTRY_POLICY_MODULATED,
    decode_seed: int = 130001,
    noise_seed: int = 130501,
    gate_seed: int = 130901,
    noise_sigma: float = 0.12,
    keep_eos_in_context: bool = True,
) -> dict[str, Any]:
    if sampling_mode not in SAMPLING_PRESETS:
        raise ValueError(f"unknown sampling_mode: {sampling_mode}")
    if entry_policy != ENTRY_POLICY_MODULATED:
        raise ValueError(f"unknown entry_policy: {entry_policy}")
    if int(model_max_ctx) < 1 or int(chunk_size) < 1:
        raise ValueError("model_max_ctx and chunk_size must be >= 1")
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
        "entry_policy": entry_policy,
        "gate_event_p_cap": GATE_EVENT_P_CAP,
        "gate_quiet_p_cap": GATE_QUIET_P_CAP,
        "keep_eos_in_context": bool(keep_eos_in_context),
        "decode_seed_init": int(decode_seed),
        "noise_seed_init": int(noise_seed),
        "gate_seed_init": int(gate_seed),
        "noise_sigma": float(noise_sigma),
        "snn_init_seed": int(proto.seeds.snn_init),
        "protocol_sha256": str(proto.config_sha256),
        "shared_maps_sha256": str(maps.digest),
        "call_budget_enabled": False,
        "token_cap_enabled": False,
        "cooldown_enabled": False,
        "private_prose_authorizes_action": False,
        "modulation_replay_persisted": True,
        "context_source": "natural_continuous_kv",
        "rng_policy": "evolved_pcg64_persisted_decode_noise_gate",
        "public_auto_mirror": False,
    }


def evaluate_opportunity_gate(
    *,
    spikes: int,
    snn: PlasticSNN,
    assoc: CenteredDeltaState,
    gate_rng: np.random.Generator,
    is_post_event: bool,
    event_p_cap: float = GATE_EVENT_P_CAP,
    quiet_p_cap: float = GATE_QUIET_P_CAP,
) -> dict[str, Any]:
    """Non-forced physical opportunity scheduler (content-free, no words/timers/rewards).

    Discloses explicitly that `scheduler_owned=True`: this decides only whether a generation
    opportunity opens (so events may genuinely stay `perceived_no_call`, and quiet periods may
    open non-spike opportunities driven by prior residual/memory state). It does NOT represent
    the individual's subjective preference or reward.
    """
    pos_v = np.maximum(0.0, snn.v_mem - float(snn.cfg.v_rest))
    subthreshold_drive = float(np.mean(pos_v))
    v_read, _s = read_centered_delta(assoc.m_mat, snn)
    v_norm = float(np.linalg.norm(v_read))
    mem_ratio = (v_norm / (float(assoc.nbar) + 1e-8)) if float(assoc.nbar) > 1e-8 else 0.0
    drive = (
        0.35 * math.tanh(max(0.0, float(spikes)) / 4.0)
        + 0.35 * math.tanh(max(0.0, subthreshold_drive) / 0.5)
        + 0.30 * math.tanh(max(0.0, mem_ratio))
    )
    cap = float(event_p_cap) if is_post_event else float(quiet_p_cap)
    p_opp = max(0.0, min(cap, cap * drive))
    u_draw = float(gate_rng.random()) if p_opp > 0.0 else 1.0
    opened = bool(p_opp > 0.0 and u_draw < p_opp)
    if opened:
        if is_post_event:
            src = "event_opportunity_with_spikes" if spikes > 0 else "event_opportunity_non_spike"
        else:
            src = "quiet_opportunity_with_spikes" if spikes > 0 else "quiet_opportunity_non_spike"
    else:
        src = "perceived_no_call" if is_post_event else "quiet_no_call"
    return {
        "gate_opened": opened,
        "decision_source": src,
        "is_post_event": bool(is_post_event),
        "spike_activity": int(spikes),
        "subthreshold_drive": round(subthreshold_drive, 6),
        "mem_readout_ratio": round(mem_ratio, 6),
        "drive": round(drive, 6),
        "p_opp": round(p_opp, 6),
        "u_draw": round(u_draw, 6),
        "scheduler_owned": True,
    }


def _local_host_fingerprint() -> str:
    return hashlib.sha256(socket.gethostname().encode("utf-8", errors="replace")).hexdigest()[:24]


def _get_process_create_time(pid: int) -> tuple[str, int | None]:
    """Return (state, create_time) strictly without guessing:
    state in {'alive', 'dead', 'unverifiable'}.
    """
    p = int(pid)
    if p <= 0:
        return "dead", None
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        ERROR_INVALID_PARAMETER = 87
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)

        class _FILETIME(ctypes.Structure):
            _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]

        k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        k32.OpenProcess.restype = ctypes.c_void_p
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.restype = ctypes.c_int
        k32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        k32.GetExitCodeProcess.restype = ctypes.c_int
        k32.GetProcessTimes.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_FILETIME),
            ctypes.POINTER(_FILETIME),
            ctypes.POINTER(_FILETIME),
            ctypes.POINTER(_FILETIME),
        ]
        k32.GetProcessTimes.restype = ctypes.c_int

        h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, p)
        if not h:
            err = int(ctypes.get_last_error())
            if err == ERROR_INVALID_PARAMETER:
                return "dead", None
            return "unverifiable", None
        try:
            exit_code = ctypes.c_uint32(0)
            if not k32.GetExitCodeProcess(h, ctypes.byref(exit_code)):
                return "unverifiable", None
            if int(exit_code.value) != STILL_ACTIVE:
                return "dead", None
            ft_c, ft_e, ft_k, ft_u = _FILETIME(), _FILETIME(), _FILETIME(), _FILETIME()
            if not k32.GetProcessTimes(h, ctypes.byref(ft_c), ctypes.byref(ft_e), ctypes.byref(ft_k), ctypes.byref(ft_u)):
                return "unverifiable", None
            ct = (int(ft_c.dwHighDateTime) << 32) | int(ft_c.dwLowDateTime)
            return "alive", ct
        finally:
            k32.CloseHandle(h)
    else:
        stat_p = Path(f"/proc/{p}/stat")
        try:
            raw = stat_p.read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            return "dead", None
        except OSError:
            return "unverifiable", None
        rp = raw.rfind(")")
        if rp < 0:
            return "unverifiable", None
        rest = raw[rp + 1 :].strip().split()
        if len(rest) <= 19:
            return "unverifiable", None
        if rest[0] == "Z":
            return "dead", None
        try:
            return "alive", int(rest[19])
        except ValueError:
            return "unverifiable", None


def _parse_lock_text(raw: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for tok in raw.strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k.strip()] = v.strip()
    return out


class FreeLifeStore:
    """Single-writer atomic SQLite WAL archive for a continuous open-ended individual (schema v2)."""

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
        self._lock_host_fp = _local_host_fingerprint()
        self._lock_home_fp = hashlib.sha256(str(self.home_dir).encode("utf-8", errors="replace")).hexdigest()[:24]
        self._last_recovered_stale_lock: dict[str, Any] | None = None
        self.conn: sqlite3.Connection | None = None

    def exists_db(self) -> bool:
        return self.db_path.is_file() and self.db_path.stat().st_size > 0

    def _read_db_run_id_readonly(self) -> str:
        if not self.exists_db():
            return ""
        try:
            con = sqlite3.connect(f"file:{self.db_path.as_posix()}?mode=ro", uri=True)
            try:
                row = con.execute("SELECT value_text FROM meta WHERE key='run_id'").fetchone()
                return str(row[0]) if (row and row[0]) else ""
            finally:
                con.close()
        except Exception:
            return ""

    def _format_lock_payload(self, token: str, run_id: str) -> bytes:
        pid = os.getpid()
        st_self, ct_self = _get_process_create_time(pid)
        ct_str = str(ct_self) if (st_self == "alive" and ct_self is not None) else ""
        parts = [
            f"token={token}",
            f"pid={pid}",
            f"utc={utc_now()}",
            f"host_sha256={self._lock_host_fp}",
            f"home_sha256={self._lock_home_fp}",
            f"run_id={run_id or 'pending'}",
        ]
        if ct_str:
            parts.append(f"proc_create_time={ct_str}")
        return (" ".join(parts)).encode("ascii")

    def _refresh_lock_run_id(self, run_id: str) -> None:
        if not self._owns_lock or not self._lock_token or self._lock_fd is None:
            return
        try:
            payload = self._format_lock_payload(self._lock_token, run_id)
            os.lseek(self._lock_fd, 0, os.SEEK_SET)
            os.ftruncate(self._lock_fd, 0)
            os.write(self._lock_fd, payload)
        except OSError:
            pass

    def inspect_lock_file(self, *, expected_run_id: str | None = None) -> dict[str, Any]:
        """Inspect lock ownership & OS process liveness without modifying any file."""
        if not self.lock_path.exists():
            return {"present": False, "recoverable_stale": False, "reason": "no_lock"}
        try:
            raw = self.lock_path.read_text(encoding="ascii", errors="strict")
        except Exception:
            return {"present": True, "recoverable_stale": False, "reason": "unknown_unreadable_lock"}
        kv = _parse_lock_text(raw)
        req = ("token", "pid", "host_sha256", "home_sha256", "run_id", "proc_create_time")
        missing = [k for k in req if not kv.get(k)]
        if missing:
            return {"present": True, "recoverable_stale": False, "reason": f"unknown_or_legacy_lock_missing:{','.join(missing)}"}
        if kv["host_sha256"] != self._lock_host_fp:
            return {"present": True, "recoverable_stale": False, "reason": "lock_belongs_to_other_host"}
        if kv["home_sha256"] != self._lock_home_fp:
            return {"present": True, "recoverable_stale": False, "reason": "lock_belongs_to_other_home"}
        exp_rid = str(expected_run_id or self._read_db_run_id_readonly() or "").strip()
        if not exp_rid or kv["run_id"] != exp_rid:
            return {"present": True, "recoverable_stale": False, "reason": "lock_run_id_mismatch_or_unverified"}
        try:
            lock_pid = int(kv["pid"])
            lock_ct = int(kv["proc_create_time"])
        except ValueError:
            return {"present": True, "recoverable_stale": False, "reason": "invalid_pid_or_create_time"}
        p_state, cur_ct = _get_process_create_time(lock_pid)
        if p_state == "unverifiable":
            return {"present": True, "recoverable_stale": False, "reason": "pid_liveness_unverifiable"}
        if p_state == "alive" and (cur_ct is None or cur_ct == lock_ct):
            return {"present": True, "recoverable_stale": False, "reason": "lock_held_by_live_process", "pid": lock_pid}
        death_reason = "pid_not_running" if p_state == "dead" else "pid_reused_different_create_time"
        return {
            "present": True,
            "recoverable_stale": True,
            "reason": death_reason,
            "token": kv["token"],
            "pid": lock_pid,
            "run_id": kv["run_id"],
            "utc": kv.get("utc", ""),
        }

    def _try_recover_stale_own_lock(self, *, expected_run_id: str | None = None) -> dict[str, Any]:
        info = self.inspect_lock_file(expected_run_id=expected_run_id)
        if not info.get("recoverable_stale"):
            return info
        reclaim_p = self.home_dir / f"free_life.lock.reclaim.{secrets.token_hex(6)}"
        try:
            os.rename(str(self.lock_path), str(reclaim_p))
        except OSError:
            return {"present": True, "recovered": False, "reason": "lock_rename_busy_or_raced"}
        try:
            re_raw = reclaim_p.read_text(encoding="ascii", errors="strict")
            re_kv = _parse_lock_text(re_raw)
            if re_kv.get("token") != info.get("token"):
                # Another process replaced the lock right before rename; restore immediately!
                try:
                    os.link(str(reclaim_p), str(self.lock_path))
                except OSError:
                    pass
                return {"present": True, "recovered": False, "reason": "lock_token_changed_during_reclaim"}
            reclaim_p.unlink()
            return {"present": False, "recovered": True, "recovered_lock": info}
        except Exception as exc:
            return {"present": True, "recovered": False, "reason": f"reclaim_verify_failed:{type(exc).__name__}"}

    def acquire_lock(self, *, allow_stale_own_recovery: bool = False, expected_run_id: str | None = None) -> None:
        if self._owns_lock:
            raise RuntimeError("already_holds_lock")
        self.home_dir.mkdir(parents=True, exist_ok=True)
        run_id_hint = str(expected_run_id or self._read_db_run_id_readonly() or "")
        token = secrets.token_hex(16)
        fd: int | None = None
        for attempt in range(2):
            try:
                fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                break
            except FileExistsError:
                if allow_stale_own_recovery and attempt == 0:
                    rec = self._try_recover_stale_own_lock(expected_run_id=expected_run_id)
                    if rec.get("recovered"):
                        self._last_recovered_stale_lock = dict(rec["recovered_lock"])
                        continue
                    raise RuntimeError(f"存档已被锁定且拒绝强解：{self.lock_path}（{rec.get('reason')}）")
                raise RuntimeError(f"存档已被锁定或上次未正常释放：{self.lock_path}")
        assert fd is not None
        try:
            os.write(fd, self._format_lock_payload(token, run_id_hint))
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
                evicted_mod_events_count INTEGER NOT NULL,
                token_ids_json TEXT NOT NULL,
                decoded_text TEXT NOT NULL,
                retained_tokens_count INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS external_events (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id TEXT NOT NULL UNIQUE,
                source_file TEXT NOT NULL,
                received_utc TEXT NOT NULL,
                label TEXT NOT NULL,
                text TEXT NOT NULL,
                total_tokens INTEGER,
                consumed_tokens INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL,
                token_ids_json TEXT,
                pending_acc_json TEXT,
                pending_mod_blob BLOB,
                pending_mod_nbar REAL,
                rollovers_during_event INTEGER NOT NULL DEFAULT 0,
                error TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS modulation_events (
                mod_id INTEGER PRIMARY KEY AUTOINCREMENT,
                abs_pos INTEGER NOT NULL,
                layer_index INTEGER NOT NULL,
                v_read_blob BLOB NOT NULL,
                nbar REAL NOT NULL,
                alpha REAL NOT NULL,
                h0_norm REAL NOT NULL,
                v_norm REAL NOT NULL,
                effective_delta_norm REAL NOT NULL,
                changed_values INTEGER NOT NULL,
                dtype TEXT NOT NULL,
                source_label TEXT NOT NULL,
                evicted_by_rollover INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS load_instances (
                load_instance_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                created_utc TEXT NOT NULL,
                pid INTEGER NOT NULL,
                mode TEXT NOT NULL,
                identity_sha256 TEXT NOT NULL,
                attestation_sha256 TEXT NOT NULL,
                transient_telemetry_json TEXT NOT NULL,
                attestation_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS run_genesis_anchor (
                anchor_id INTEGER PRIMARY KEY CHECK (anchor_id = 1),
                schema_version TEXT NOT NULL,
                run_id TEXT NOT NULL UNIQUE,
                run_genesis_nonce TEXT NOT NULL,
                identity_sha256 TEXT NOT NULL,
                created_utc TEXT NOT NULL,
                binding_sha256 TEXT NOT NULL
            );
            CREATE TRIGGER IF NOT EXISTS trg_run_genesis_anchor_no_update
            BEFORE UPDATE ON run_genesis_anchor
            BEGIN
                SELECT RAISE(ABORT, 'run_genesis_anchor_immutable');
            END;
            CREATE TRIGGER IF NOT EXISTS trg_run_genesis_anchor_no_delete
            BEFORE DELETE ON run_genesis_anchor
            BEGIN
                SELECT RAISE(ABORT, 'run_genesis_anchor_immutable');
            END;
            """
        )
        ensure_open_world_schema(self.conn)

    def record_load_instance(self, record: dict[str, Any]) -> None:
        """Persist a new independent v2 load-instance attestation; reject legacy v1 & cross-run swaps."""
        assert self.conn is not None
        self._ensure_schema()
        lid = str(record["load_instance_id"])
        run_id_s = str(record["run_id"])
        schema_s = str(record.get("proof_schema") or "").strip()
        nonce_s = str(record.get("run_genesis_nonce") or "").strip()
        created_s = str(record.get("loaded_utc") or utc_now())
        pid_i = int(record.get("pid") or os.getpid())
        mode_s = str(record.get("mode") or "unknown")
        id_sha_s = str(record.get("model_identity_sha256") or "")
        att_sha_s = str(record.get("attestation_sha256") or "")
        tel_json = json.dumps(record.get("transient_telemetry") or {}, sort_keys=True, ensure_ascii=False)
        att_json = json.dumps(record, sort_keys=True, ensure_ascii=False)
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            if schema_s == LOAD_ATTESTATION_SCHEMA_LEGACY_V1:
                raise ValueError("legacy_v1_load_attestation_readonly_cannot_attach_to_active_run")
            if schema_s and schema_s != LOAD_ATTESTATION_SCHEMA_V2:
                raise ValueError(f"unsupported_load_attestation_schema:{schema_s}")
            meta_run_row = self.conn.execute("SELECT value_text FROM meta WHERE key='run_id'").fetchone()
            meta_nonce_row = self.conn.execute("SELECT value_text FROM meta WHERE key='run_genesis_nonce'").fetchone()
            if meta_run_row and str(meta_run_row[0] or "") != run_id_s:
                raise ValueError(f"load_instance_run_id_mismatch:{run_id_s}!={meta_run_row[0]}")
            if meta_nonce_row and str(meta_nonce_row[0] or ""):
                if not nonce_s or nonce_s != str(meta_nonce_row[0]):
                    raise ValueError("load_instance_run_genesis_nonce_mismatch")
            existing = self.conn.execute(
                "SELECT run_id, pid, mode, identity_sha256, attestation_sha256, attestation_json FROM load_instances WHERE load_instance_id=?",
                (lid,),
            ).fetchone()
            if existing is not None:
                if (
                    str(existing["run_id"]) != run_id_s
                    or int(existing["pid"]) != pid_i
                    or str(existing["mode"]) != mode_s
                    or str(existing["identity_sha256"]) != id_sha_s
                    or str(existing["attestation_sha256"]) != att_sha_s
                    or str(existing["attestation_json"]) != att_json
                ):
                    raise ValueError(f"load_instance_id_conflict:{lid}")
                self.conn.execute("COMMIT")
                return
            self.conn.execute(
                "INSERT INTO load_instances("
                "load_instance_id, run_id, created_utc, pid, mode, identity_sha256, "
                "attestation_sha256, transient_telemetry_json, attestation_json"
                ") VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (lid, run_id_s, created_s, pid_i, mode_s, id_sha_s, att_sha_s, tel_json, att_json),
            )
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def list_load_instances(self) -> list[dict[str, Any]]:
        assert self.conn is not None
        self._ensure_schema()
        rows = self.conn.execute("SELECT * FROM load_instances ORDER BY created_utc ASC, load_instance_id ASC").fetchall()
        return [dict(r) for r in rows]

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
        gate_rng_state: dict[str, Any],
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
            id_sha = canonical_sha256(canon_id)
            genesis_nonce = secrets.token_hex(16)
            genesis_binding = compute_run_genesis_binding_sha256(
                run_id=run_id,
                run_genesis_nonce=genesis_nonce,
                identity_sha256=id_sha,
                created_utc=now,
                schema=RUN_GENESIS_SCHEMA_V2,
            )
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                self._set_meta("free_schema_version", str(FREE_SCHEMA_VERSION))
                self._set_meta("run_id", run_id)
                self._set_meta("run_genesis_schema", RUN_GENESIS_SCHEMA_V2)
                self._set_meta("run_genesis_nonce", genesis_nonce)
                self._set_meta("run_genesis_binding_sha256", genesis_binding)
                self._set_meta("backend_kind", backend_kind)
                self._set_meta("is_formal", "1" if is_formal else "0")
                self._set_meta("identity_json", json.dumps(canon_id, ensure_ascii=False, sort_keys=True))
                self._set_meta("identity_sha256", id_sha)
                self._set_meta("config_json", json.dumps(config, ensure_ascii=False, sort_keys=True))
                self._set_meta("config_sha256", canonical_sha256(config))
                self._set_meta("run_state", "clean_idle")
                self._set_meta("next_gen_seq", "0")
                self._set_meta("context_start_abs_pos", "0")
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
                self._set_meta("gate_rng_state_json", json.dumps(gate_rng_state, sort_keys=True))
                self._set_meta("created_utc", now)
                self._set_meta("updated_utc", now)
                self.conn.execute(
                    "INSERT INTO run_genesis_anchor(anchor_id, schema_version, run_id, run_genesis_nonce, identity_sha256, created_utc, binding_sha256) "
                    "VALUES(1, ?, ?, ?, ?, ?, ?)",
                    (RUN_GENESIS_SCHEMA_V2, run_id, genesis_nonce, id_sha, now, genesis_binding),
                )
                self.conn.execute("COMMIT")
            except Exception:
                self.conn.execute("ROLLBACK")
                raise
            self._refresh_lock_run_id(run_id)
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
        recover_stale_own_lock: bool = True,
    ) -> dict[str, Any]:
        if not self.exists_db():
            raise FileNotFoundError(f"未找到可恢复存档：{self.db_path}")
        self.acquire_lock(allow_stale_own_recovery=recover_stale_own_lock)
        try:
            con = sqlite3.connect(str(self.db_path), isolation_level=None)
            con.row_factory = sqlite3.Row
            chk = con.execute("PRAGMA integrity_check").fetchone()[0]
            if chk != "ok":
                con.close()
                raise RuntimeError(f"数据库完整性失败：{chk}")
            tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            meta_sv = con.execute("SELECT value_text FROM meta WHERE key='free_schema_version'").fetchone() if "meta" in tables else None
            if meta_sv is None or meta_sv[0] != str(FREE_SCHEMA_VERSION):
                con.close()
                raise RuntimeError(f"拒绝恢复旧版或不支持的 free_schema_version：{None if meta_sv is None else meta_sv[0]}（要求 {FREE_SCHEMA_VERSION}）")
            missing = {"meta", "timeline", "utterances", "context_archive", "external_events", "modulation_events", "world_deltas"} - tables
            if missing:
                con.close()
                raise RuntimeError(f"存档缺少必要数据表：{sorted(missing)}")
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
            # Explicit separation: legacy v1 archives lacking genesis anchor/nonce are READ-ONLY!
            if not st.get("run_genesis_nonce") or not st.get("run_genesis_schema"):
                raise RuntimeError("legacy_v1_archive_readonly: 缺少 run_genesis_nonce/anchor，旧档仅允许只读核查，禁止继续写入")
            if st["run_genesis_schema"] != RUN_GENESIS_SCHEMA_V2:
                raise RuntimeError(f"unsupported_run_genesis_schema:{st['run_genesis_schema']}")
            has_anchor = con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='run_genesis_anchor'"
            ).fetchone()
            if not has_anchor:
                raise RuntimeError("missing_run_genesis_anchor: 拒绝恢复缺少不可变创生锚点的存档")
            anc = con.execute("SELECT * FROM run_genesis_anchor WHERE anchor_id=1").fetchone()
            if anc is None:
                raise RuntimeError("missing_run_genesis_anchor_row: 创生锚点记录缺失，拒绝恢复")
            if (
                str(anc["schema_version"]) != RUN_GENESIS_SCHEMA_V2
                or str(anc["run_id"]) != str(st["run_id"])
                or str(anc["run_genesis_nonce"]) != str(st["run_genesis_nonce"])
                or str(anc["identity_sha256"]) != str(st["identity_sha256"])
                or str(anc["created_utc"]) != str(st["created_utc"])
                or str(anc["binding_sha256"]) != str(st["run_genesis_binding_sha256"])
            ):
                raise RuntimeError("run_genesis_anchor_mismatch: meta 与不可变创生锚点不一致，拒绝恢复")
            ok_g, g_rsn = verify_run_genesis_chain(
                run_id=str(anc["run_id"]),
                run_genesis_nonce=str(anc["run_genesis_nonce"]),
                identity_sha256=str(anc["identity_sha256"]),
                created_utc=str(anc["created_utc"]),
                expected_binding_sha256=str(anc["binding_sha256"]),
                schema=str(anc["schema_version"]),
            )
            if not ok_g:
                raise RuntimeError(f"run_genesis_chain_invalid:{g_rsn}")
            self._ensure_schema()
            if self._last_recovered_stale_lock is not None:
                try:
                    self.conn.execute(
                        "INSERT INTO timeline(utc, event_kind, decision_source, status, detail_json) VALUES(?, ?, ?, ?, ?)",
                        (
                            utc_now(),
                            "stale_lock_recovered",
                            "open_for_resume",
                            "recovered_provably_dead_own_lock",
                            json.dumps(self._last_recovered_stale_lock, ensure_ascii=False),
                        ),
                    )
                except Exception:
                    pass
                st["recovered_stale_lock"] = dict(self._last_recovered_stale_lock)
                self._last_recovered_stale_lock = None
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
            "free_schema_version": int(meta["free_schema_version"]),
            "run_id": meta["run_id"],
            "run_genesis_schema": str(meta.get("run_genesis_schema") or ""),
            "run_genesis_nonce": str(meta.get("run_genesis_nonce") or ""),
            "run_genesis_binding_sha256": str(meta.get("run_genesis_binding_sha256") or ""),
            "created_utc": str(meta.get("created_utc") or ""),
            "backend_kind": meta["backend_kind"],
            "is_formal": meta["is_formal"] == "1",
            "identity_sha256": meta["identity_sha256"],
            "config_sha256": meta["config_sha256"],
            "config": json.loads(meta["config_json"]),
            "run_state": meta["run_state"],
            "next_gen_seq": int(meta["next_gen_seq"]),
            "context_start_abs_pos": int(meta["context_start_abs_pos"]),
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
            "gate_rng_state": json.loads(meta["gate_rng_state_json"]),
            "updated_utc": meta["updated_utc"],
        }

    def enqueue_event(self, *, event_id: str, text: str, label: str = "external_event", source_file: str = "api") -> bool:
        """Persist an external event idempotently (`pending`). Returns True if newly inserted."""
        assert self.conn is not None
        if not event_id or not isinstance(text, str) or not text.strip():
            return False
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            cur = self.conn.execute(
                "INSERT OR IGNORE INTO external_events(event_id, source_file, received_utc, label, text, status) "
                "VALUES(?, ?, ?, ?, ?, 'pending')",
                (str(event_id), str(source_file), utc_now(), str(label), text),
            )
            self.conn.execute("COMMIT")
            return cur.rowcount > 0
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def stage_inbox_event_files(self) -> int:
        """Reliably import incoming JSON drop-files one by one into SQLite; only move AFTER commit."""
        if not self.inbox_events_dir.is_dir():
            return 0
        staged_dir = self.inbox_events_dir / "_staged"
        added = 0
        for p in sorted(self.inbox_events_dir.glob("*.json")):
            raw = p.read_bytes()
            try:
                obj = json.loads(raw.decode("utf-8"))
            except Exception:
                continue
            if not isinstance(obj, dict) or not isinstance(obj.get("text"), str) or not obj["text"].strip():
                continue
            eid = str(obj.get("event_id") or f"{p.stem}:{hashlib.sha256(raw).hexdigest()[:12]}")
            inserted = self.enqueue_event(
                event_id=eid,
                text=obj["text"],
                label=str(obj.get("label", "external_event")),
                source_file=p.name,
            )
            if inserted:
                added += 1
            staged_dir.mkdir(parents=True, exist_ok=True)
            p.replace(staged_dir / p.name)
        return added

    def stage_world_deltas(self) -> int:
        """Convert undelivered real world changes/receipts into normal objective external events once."""
        assert self.conn is not None
        deltas = list_undelivered_world_deltas(self.conn)
        added = 0
        for d in deltas:
            eid = f"world_delta_{d['delta_id']}"
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self.conn.execute(
                    "INSERT OR IGNORE INTO external_events(event_id, source_file, received_utc, label, text, status) "
                    "VALUES(?, 'world_deltas', ?, 'world_consequence', ?, 'pending')",
                    (eid, utc_now(), str(d["summary_text"])),
                )
                self.conn.execute(
                    "UPDATE world_deltas SET delivered_event_id=? WHERE delta_id=? AND delivered_event_id IS NULL",
                    (eid, int(d["delta_id"])),
                )
                self.conn.execute("COMMIT")
                if cur.rowcount > 0:
                    added += 1
            except Exception:
                self.conn.execute("ROLLBACK")
                raise
        return added

    def retract_external_event_remainder(self, *, event_id: str, reason: str = "retracted_remainder") -> dict[str, Any]:
        """Retract ONLY the unconsumed tail of an event in `external_events` without erasing perceived prefix."""
        assert self.conn is not None
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            row = self.conn.execute(
                "SELECT event_id, status, consumed_tokens, total_tokens, pending_acc_json FROM external_events WHERE event_id=?",
                (str(event_id),),
            ).fetchone()
            if row is None:
                self.conn.execute("COMMIT")
                return {"found": False, "updated": False, "status": "not_found", "consumed_tokens": 0, "total_tokens": None, "pending_acc": None}
            st = str(row["status"] or "")
            c_tok = int(row["consumed_tokens"] or 0)
            t_tok = int(row["total_tokens"]) if row["total_tokens"] is not None else None
            if st == "consumed":
                self.conn.execute("COMMIT")
                return {"found": True, "updated": False, "status": "consumed", "consumed_tokens": c_tok, "total_tokens": t_tok, "pending_acc": None}
            if st in ("retracted", "partial_retracted"):
                self.conn.execute("COMMIT")
                return {"found": True, "updated": False, "status": st, "consumed_tokens": c_tok, "total_tokens": t_tok, "pending_acc": None}
            pending_acc_obj = None
            if c_tok > 0 and row["pending_acc_json"]:
                try:
                    parsed_pa = json.loads(str(row["pending_acc_json"]))
                    if isinstance(parsed_pa, dict) and int(parsed_pa.get("count") or 0) > 0:
                        pending_acc_obj = parsed_pa
                except Exception:
                    pending_acc_obj = None
            new_st = "partial_retracted" if c_tok > 0 else "retracted"
            self.conn.execute(
                "UPDATE external_events SET status=?, pending_acc_json=NULL, pending_mod_blob=NULL, pending_mod_nbar=NULL, error='' WHERE event_id=?",
                (new_st, str(event_id)),
            )
            self.conn.execute(
                "INSERT INTO timeline(utc, event_kind, decision_source, status, detail_json) VALUES(?, ?, ?, ?, ?)",
                (
                    utc_now(),
                    "event_retracted",
                    "explicit_retract",
                    new_st,
                    json.dumps({"event_id": str(event_id), "consumed_tokens_preserved": c_tok, "total_tokens": t_tok, "reason": str(reason)[:200]}, ensure_ascii=False),
                ),
            )
            self.conn.execute("COMMIT")
            return {"found": True, "updated": True, "status": new_st, "consumed_tokens": c_tok, "total_tokens": t_tok, "pending_acc": pending_acc_obj}
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def fetch_next_unconsumed_event(self) -> dict[str, Any] | None:
        assert self.conn is not None
        r = self.conn.execute(
            "SELECT * FROM external_events WHERE status IN ('in_progress', 'pending') "
            "ORDER BY CASE WHEN status='in_progress' THEN 0 ELSE 1 END, seq ASC LIMIT 1"
        ).fetchone()
        if r is None:
            return None
        return dict(r)

    def fetch_active_modulations(self, context_start_abs_pos: int) -> list[dict[str, Any]]:
        assert self.conn is not None
        rows = self.conn.execute(
            "SELECT mod_id, abs_pos, layer_index, v_read_blob, nbar, alpha, h0_norm, v_norm, effective_delta_norm, changed_values, dtype, source_label "
            "FROM modulation_events WHERE evicted_by_rollover=0 AND abs_pos>=? ORDER BY abs_pos ASC, mod_id ASC",
            (int(context_start_abs_pos),),
        ).fetchall()
        out = []
        for r in rows:
            out.append({
                "mod_id": int(r["mod_id"]),
                "abs_pos": int(r["abs_pos"]),
                "layer_index": int(r["layer_index"]),
                "v_read": np.frombuffer(r["v_read_blob"], dtype=np.float64).copy(),
                "nbar": float(r["nbar"]),
                "alpha": float(r["alpha"]),
                "source_label": str(r["source_label"]),
            })
        return out

    def save_checkpoint(
        self,
        *,
        run_state: str,
        next_gen_seq: int,
        context_start_abs_pos: int,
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
        gate_rng_state: dict[str, Any],
        timeline_entry: tuple[str, str, str, dict[str, Any]] | None = None,
        utterance_row: tuple[Any, ...] | None = None,
        archive_row: tuple[Any, ...] | None = None,
        event_update: dict[str, Any] | None = None,
        new_modulation: dict[str, Any] | None = None,
        evict_mods_below_abs_pos: int | None = None,
    ) -> None:
        assert self.conn is not None
        now = utc_now()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            self._set_meta("run_state", run_state)
            self._set_meta("next_gen_seq", str(int(next_gen_seq)))
            self._set_meta("context_start_abs_pos", str(int(context_start_abs_pos)))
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
            self._set_meta("gate_rng_state_json", json.dumps(gate_rng_state, sort_keys=True))
            self._set_meta("updated_utc", now)
            if evict_mods_below_abs_pos is not None:
                self.conn.execute(
                    "UPDATE modulation_events SET evicted_by_rollover=1 WHERE evicted_by_rollover=0 AND abs_pos<?",
                    (int(evict_mods_below_abs_pos),),
                )
            if new_modulation is not None:
                self.conn.execute(
                    "INSERT INTO modulation_events(abs_pos, layer_index, v_read_blob, nbar, alpha, h0_norm, v_norm, effective_delta_norm, changed_values, dtype, source_label, evicted_by_rollover) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)",
                    (
                        int(new_modulation["abs_pos"]),
                        int(new_modulation["layer_index"]),
                        np.asarray(new_modulation["v_read"], dtype=np.float64).tobytes(),
                        float(new_modulation["nbar"]),
                        float(new_modulation["alpha"]),
                        float(new_modulation["h0_norm"]),
                        float(new_modulation["v_norm"]),
                        float(new_modulation["effective_delta_norm"]),
                        int(new_modulation["changed_values"]),
                        str(new_modulation["dtype"]),
                        str(new_modulation["source_label"]),
                    ),
                )
            if event_update is not None:
                self.conn.execute(
                    "UPDATE external_events SET total_tokens=?, consumed_tokens=?, status=?, token_ids_json=?, "
                    "pending_acc_json=?, pending_mod_blob=?, pending_mod_nbar=?, rollovers_during_event=?, error=? "
                    "WHERE event_id=?",
                    (
                        event_update["total_tokens"],
                        int(event_update["consumed_tokens"]),
                        str(event_update["status"]),
                        event_update["token_ids_json"],
                        event_update["pending_acc_json"],
                        event_update["pending_mod_blob"],
                        event_update["pending_mod_nbar"],
                        int(event_update["rollovers_during_event"]),
                        str(event_update.get("error", "")),
                        str(event_update["event_id"]),
                    ),
                )
            if archive_row is not None:
                self.conn.execute(
                    "INSERT INTO context_archive(utc, reason, lossless, dropped_tokens_count, evicted_mod_events_count, token_ids_json, decoded_text, retained_tokens_count) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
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


def read_free_status_readonly(home_dir: str | Path) -> dict[str, Any]:
    """Read-only status summary (NEVER leaks private prose or event text)."""
    home = Path(home_dir).expanduser().resolve()
    db = home / "free_life.sqlite3"
    if not db.is_file():
        raise FileNotFoundError(f"未找到存档：{db}")
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        meta = {r["key"]: r["value_text"] for r in con.execute("SELECT key, value_text FROM meta WHERE value_text IS NOT NULL").fetchall()}
        sv = int(meta.get("free_schema_version", "1"))
        utt_cnt = int(con.execute("SELECT COUNT(*) FROM utterances").fetchone()[0])
        tl_cnt = int(con.execute("SELECT COUNT(*) FROM timeline").fetchone()[0])
        arch_cnt = int(con.execute("SELECT COUNT(*) FROM context_archive").fetchone()[0])
        entries_cnt = int(con.execute("SELECT COUNT(*) FROM entries WHERE state='active'").fetchone()[0])
        inbox_cnt = int(con.execute("SELECT COUNT(*) FROM public_inbox").fetchone()[0])
        sub_cnt = int(con.execute("SELECT COUNT(*) FROM submissions").fetchone()[0])
        pending_ev = (
            int(con.execute("SELECT COUNT(*) FROM external_events WHERE status IN ('pending','in_progress')").fetchone()[0])
            if "external_events" in tables
            else 0
        )
        consumed_ev = (
            int(con.execute("SELECT COUNT(*) FROM external_events WHERE status='consumed'").fetchone()[0])
            if "external_events" in tables
            else 0
        )
        active_mods = (
            int(con.execute("SELECT COUNT(*) FROM modulation_events WHERE evicted_by_rollover=0").fetchone()[0])
            if "modulation_events" in tables
            else 0
        )
        deltas_cnt = (
            int(con.execute("SELECT COUNT(*) FROM world_deltas").fetchone()[0])
            if "world_deltas" in tables
            else 0
        )
        recent_tl = [dict(r) for r in con.execute("SELECT seq, utc, event_kind, decision_source, status FROM timeline ORDER BY seq DESC LIMIT 8").fetchall()]
    finally:
        con.close()
    cfg = json.loads(meta["config_json"])
    return {
        "free_schema_version": sv,
        "run_id": meta["run_id"],
        "backend_kind": meta["backend_kind"],
        "is_formal": meta["is_formal"] == "1",
        "run_state": meta["run_state"],
        "lock_present": (home / "free_life.lock").exists(),
        "pause_flag": (home / "control" / "pause.flag").exists(),
        "stop_flag": (home / "control" / "stop.flag").exists(),
        "sampling_mode": cfg["sampling_mode"],
        "entry_policy": cfg.get("entry_policy", "legacy_unconditional"),
        "enable_layer18_mod": bool(cfg.get("enable_layer18_mod", False)),
        "next_gen_seq": int(meta["next_gen_seq"]),
        "utterances_completed": utt_cnt,
        "has_pending_generation": bool(meta.get("pending_generation_json")),
        "external_events_pending": pending_ev,
        "external_events_consumed": consumed_ev,
        "active_modulation_events": active_mods,
        "world_deltas_logged": deltas_cnt,
        "context_start_abs_pos": int(meta.get("context_start_abs_pos", "0")),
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
        "private_prose_authorizes_action": False,
        "public_auto_mirror": False,
        "scheduler_note": "机会门仅由内容无关的物理状态（脉冲/阈下电位/记忆读出比）与独立门控随机流调度，可不调用、也不只认单次脉冲；不代表主观喜好或奖励。",
        "channel_note": "私下文字绝不扫描或自动授权；仅独立授权端口可提交到隔离媒介与本地收件箱。",
    }


def forward_tokens_chunked(
    backend: Any,
    token_ids: list[int],
    *,
    past_kv: Any = None,
    chunk_size: int = 256,
    on_token_hidden: Callable[[np.ndarray, int], None] | None = None,
    mod_schedule: dict[int, tuple[np.ndarray, float]] | None = None,
) -> tuple[Any, np.ndarray, list[dict[str, Any]]]:
    """Forward tokens strictly in order with exact KV continuity and arbitrary relative-pos modulation replay.

    `mod_schedule` maps relative position `0 <= rel_pos < len(token_ids)` -> `(v_read, nbar)`.
    Never truncates. Returns `(new_past_kv, last_logits_f32_np, applied_mod_records)`.
    """
    if not token_ids:
        raise ValueError("token_ids must be non-empty")
    torch = backend.torch
    cs = max(1, int(chunk_size))
    total = len(token_ids)
    cur_kv = past_kv
    last_logits = None
    pos_cursor = 0
    applied_mods: list[dict[str, Any]] = []
    schedule = mod_schedule or {}

    for start in range(0, total, cs):
        chunk = token_ids[start : start + cs]
        chunk_mods = {
            (rel - start): val
            for rel, val in schedule.items()
            if start <= rel < (start + len(chunk))
        }
        is_last_chunk = (start + len(chunk)) >= total
        cap_buf: list[np.ndarray] = []

        def _hook(_m: Any, _inp: Any, out: Any) -> Any:
            is_tup = isinstance(out, tuple)
            h = out[0] if is_tup else out
            if on_token_hidden is not None:
                cap_buf.append(h[0, :, :].detach().to(torch.float64).cpu().numpy())
            if not chunk_mods:
                return out
            new_h = h.clone()
            for local_pos in sorted(chunk_mods.keys()):
                v_read, nbar = chunk_mods[local_pos]
                v_np = np.asarray(v_read, dtype=np.float64).reshape(-1)
                v_norm = float(np.linalg.norm(v_np))
                orig_pos = new_h[0, local_pos, :]
                orig_f = orig_pos.detach().to(torch.float32)
                h0_norm = float(torch.linalg.norm(orig_f).item())
                if h0_norm <= 1e-12 or v_norm <= 1e-12:
                    continue
                alpha = compute_fusion_alpha(v_norm, nbar)
                v_t = torch.from_numpy(v_np / v_norm).to(device=h.device, dtype=torch.float32)
                fused = (1.0 - alpha) * orig_f + alpha * h0_norm * v_t
                new_pos = fused.to(h.dtype)
                eff = new_pos.to(torch.float32) - orig_f
                eff_norm = float(torch.linalg.norm(eff).item())
                changed = int(torch.count_nonzero(new_pos != orig_pos).item())
                new_h[0, local_pos, :] = new_pos
                applied_mods.append({
                    "rel_pos": int(start + local_pos),
                    "layer_index": int(backend.layer_index),
                    "v_read": v_np,
                    "nbar": float(nbar),
                    "alpha": float(alpha),
                    "h0_norm": float(h0_norm),
                    "v_norm": float(v_norm),
                    "effective_delta_norm": eff_norm,
                    "changed_values": changed,
                    "dtype": str(h.dtype),
                })
            return (new_h,) + out[1:] if is_tup else new_h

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
    return cur_kv, last_logits, applied_mods


class FreeLifeRunner:
    """Continuous open-ended individual preserving live KV, exact modulation replay, evolved RNGs, and reliable event queue."""

    def __init__(self, store: FreeLifeStore, backend: Any, proto: Any, maps: Any, state: dict[str, Any]) -> None:
        self.store = store
        self.backend = backend
        self.proto = proto
        self.maps = maps
        self.cfg = state["config"]
        self.run_id = state["run_id"]
        self.run_genesis_schema = str(state.get("run_genesis_schema") or "")
        self.run_genesis_nonce = str(state.get("run_genesis_nonce") or "")
        self.run_genesis_binding_sha256 = str(state.get("run_genesis_binding_sha256") or "")
        self.active_load_instance_id: str = ""
        self.run_state = state["run_state"]
        self.next_gen_seq = int(state["next_gen_seq"])
        self.context_start_abs_pos = int(state["context_start_abs_pos"])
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

        bg_g = np.random.PCG64()
        bg_g.state = state["gate_rng_state"]
        self.gate_rng = np.random.Generator(bg_g)

        self.auth_port = AuthorizedSubmissionPort(self.run_id)
        self.past_kv: Any = None
        self.last_logits: np.ndarray | None = None
        self._stop_set = set(int(x) for x in backend.stop_token_ids)
        self._model_max_ctx = int(self.cfg["model_max_ctx"])
        self._chunk_size = int(self.cfg["chunk_size"])
        self._layer_index = int(self.cfg["layer_index"])

        if self.active_context_ids:
            self._rebuild_kv_exact()

    def _rebuild_kv_exact(self) -> int:
        """Rebuild live KV from saved exact token IDs AND replay all active layer-18 modulations."""
        active_mods = self.store.fetch_active_modulations(self.context_start_abs_pos)
        mod_schedule: dict[int, tuple[np.ndarray, float]] = {}
        for m in active_mods:
            if int(m["layer_index"]) != int(self.backend.layer_index) or int(m["layer_index"]) != self._layer_index:
                self.run_state = "failed_halted"
                self._checkpoint(timeline_entry=("kv_rebuild_failed", "modulation_replay", "layer_mismatch", {"mod_id": m["mod_id"]}))
                raise RuntimeError(f"modulation_layer_mismatch:mod_id={m['mod_id']}")
            rel = int(m["abs_pos"]) - self.context_start_abs_pos
            if not (0 <= rel < len(self.active_context_ids)):
                self.run_state = "failed_halted"
                self._checkpoint(timeline_entry=("kv_rebuild_failed", "modulation_replay", "rel_pos_out_of_bounds", {"mod_id": m["mod_id"], "rel": rel}))
                raise RuntimeError(f"modulation_rel_pos_out_of_bounds:rel={rel}")
            if m["v_read"].size != int(self.backend.hidden_size):
                self.run_state = "failed_halted"
                self._checkpoint(timeline_entry=("kv_rebuild_failed", "modulation_replay", "hidden_size_mismatch", {"mod_id": m["mod_id"]}))
                raise RuntimeError(f"modulation_hidden_size_mismatch:{m['v_read'].size}!={self.backend.hidden_size}")
            mod_schedule[rel] = (m["v_read"], float(m["nbar"]))

        self.past_kv, self.last_logits, replayed = forward_tokens_chunked(
            self.backend,
            self.active_context_ids,
            past_kv=None,
            chunk_size=self._chunk_size,
            on_token_hidden=None,
            mod_schedule=mod_schedule,
        )
        if len(replayed) != len(mod_schedule):
            self.run_state = "failed_halted"
            self._checkpoint(
                timeline_entry=(
                    "kv_rebuild_failed",
                    "modulation_replay",
                    "incomplete_replay",
                    {"expected": len(mod_schedule), "replayed": len(replayed)},
                )
            )
            raise RuntimeError(f"modulation_replay_incomplete:expected={len(mod_schedule)},got={len(replayed)}")
        return len(replayed)

    def _evict_for_capacity(
        self,
        incoming_count: int,
        *,
        event_update_override: dict[str, Any] | None = None,
        pending_gen_sync_fn: Callable[[int], dict[str, Any]] | None = None,
    ) -> int:
        """Roll out earliest prefix of `active_context_ids` so `incoming_count <= model_max_ctx` fits.

        NEVER drops incoming tail! Archives dropped prefix verbatim with `lossless=0` and marks
        evicted modulation records. Syncs pending generation or perception cursor atomically in the
        same checkpoint transaction when provided so rollover never mixes stale state with new ctx.
        Returns count of rollovers performed (0 or 1).
        """
        if incoming_count > self._model_max_ctx:
            raise ValueError(f"subchunk {incoming_count} > model_max_ctx {self._model_max_ctx}")
        needed = len(self.active_context_ids) + incoming_count - self._model_max_ctx
        if needed <= 0:
            return 0

        drop_n = min(len(self.active_context_ids), max(needed, len(self.active_context_ids) // 4))
        dropped = self.active_context_ids[:drop_n]
        retained = self.active_context_ids[drop_n:]
        new_start_abs = self.context_start_abs_pos + drop_n
        active_before = self.store.fetch_active_modulations(self.context_start_abs_pos)
        evicted_mods = sum(1 for m in active_before if int(m["abs_pos"]) < new_start_abs)
        dropped_txt = self.backend.decode_tokens(dropped)

        self.active_context_ids = retained
        self.context_start_abs_pos = new_start_abs
        self.total_context_rollovers += 1
        if pending_gen_sync_fn is not None:
            self.pending_gen = pending_gen_sync_fn(evicted_mods)
        ev_upd = None
        if event_update_override is not None:
            ev_upd = dict(event_update_override)
            ev_upd["rollovers_during_event"] = int(ev_upd.get("rollovers_during_event", 0)) + 1
        self._checkpoint(
            event_update=ev_upd,
            archive_row=(
                "context_window_rollover",
                0,
                len(dropped),
                evicted_mods,
                json.dumps(dropped),
                dropped_txt,
                len(retained),
            ),
            timeline_entry=(
                "context_rollover",
                "machine_max_ctx",
                "rolling_window_lossy_prefix_archived",
                {
                    "dropped_tokens": len(dropped),
                    "evicted_mod_events": evicted_mods,
                    "retained_tokens": len(retained),
                    "incoming_tokens": incoming_count,
                    "new_context_start_abs_pos": new_start_abs,
                    "lossless": False,
                    "synced_pending_gen": pending_gen_sync_fn is not None,
                    "synced_event_cursor": ev_upd is not None,
                },
            ),
            evict_mods_below_abs_pos=new_start_abs,
        )
        if retained:
            self._rebuild_kv_exact()
        else:
            self.past_kv = None
            self.last_logits = None
        return 1

    def _checkpoint(
        self,
        *,
        timeline_entry: tuple[str, str, str, dict[str, Any]] | None = None,
        utterance_row: tuple[Any, ...] | None = None,
        archive_row: tuple[Any, ...] | None = None,
        event_update: dict[str, Any] | None = None,
        new_modulation: dict[str, Any] | None = None,
        evict_mods_below_abs_pos: int | None = None,
    ) -> None:
        self.store.save_checkpoint(
            run_state=self.run_state,
            next_gen_seq=self.next_gen_seq,
            context_start_abs_pos=self.context_start_abs_pos,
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
            gate_rng_state=self.gate_rng.bit_generator.state,
            timeline_entry=timeline_entry,
            utterance_row=utterance_row,
            archive_row=archive_row,
            event_update=event_update,
            new_modulation=new_modulation,
            evict_mods_below_abs_pos=evict_mods_below_abs_pos,
        )

    def _check_external_signal(self, deadline_mono: float | None) -> str | None:
        if self.store.stop_flag.exists():
            return "stopped_by_user"
        if self.store.pause_flag.exists():
            return "paused_by_user"
        if deadline_mono is not None and time.monotonic() >= deadline_mono:
            return "machine_wall_limit"
        return None

    def flush_group_accumulator(self, acc_dict: dict[str, Any] | None, *, label: str = "segmented_group_flush") -> bool:
        """Commit one deferred CenteredEpisodeAccumulator across technical segments exactly once."""
        if not acc_dict or int(acc_dict.get("count") or 0) <= 0:
            return False
        acc = CenteredEpisodeAccumulator(self.snn.cfg.n_neurons, self.backend.hidden_size)
        acc.sum_raw_phi = np.asarray(acc_dict["sum_raw_phi"], dtype=np.float64)
        acc.sum_h = np.asarray(acc_dict["sum_h"], dtype=np.float64)
        acc.count = int(acc_dict["count"])
        acc.spikes = int(acc_dict.get("spikes") or 0)
        a_raw, hbar = acc.finalize_raw()
        self.assoc, wm = write_centered_delta(self.assoc, a_raw, hbar)
        self._checkpoint(
            timeline_entry=(
                "assoc_group_writeback",
                label,
                "committed_once",
                {"count": acc.count, "spikes": acc.spikes, "assoc_wrote": bool(wm.get("wrote", False))},
            )
        )
        return bool(wm.get("wrote", False))

    def perceive_external_event_row(
        self,
        ev_row: dict[str, Any],
        *,
        deadline_mono: float | None = None,
        external_interrupt_cb: Callable[[int], str | None] | None = None,
        defer_assoc_writeback: bool = False,
        external_group_acc: dict[str, Any] | None = None,
        is_logical_event_start: bool = True,
        is_logical_event_end: bool = True,
        external_pending_mod: dict[str, Any] | None = None,
        precomputed_token_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        """Losslessly chunk-perceive ONE queued external_events row with pause/resume cursor & rollover.

        - Oversized events (> model_max_ctx) roll out prior context honestly while feeding ALL
          event tokens and keeping the tail intact.
        - Never marks `status='consumed'` until `consumed_tokens == total_tokens`.
        - Never drops or duplicates tokens on pause/resume.
        """
        event_id = str(ev_row["event_id"])
        label = str(ev_row["label"])
        text = str(ev_row["text"])
        if ev_row.get("token_ids_json"):
            ids = [int(x) for x in json.loads(ev_row["token_ids_json"])]
        elif precomputed_token_ids is not None:
            ids = [int(x) for x in precomputed_token_ids]
        else:
            ids = self.backend.tokenize_raw(text)
        total_toks = len(ids)
        consumed = int(ev_row.get("consumed_tokens") or 0)
        rollovers_here = int(ev_row.get("rollovers_during_event") or 0)

        if total_toks == 0:
            self._checkpoint(
                event_update={
                    "event_id": event_id, "total_tokens": 0, "consumed_tokens": 0,
                    "status": "consumed", "token_ids_json": "[]",
                    "pending_acc_json": None, "pending_mod_blob": None, "pending_mod_nbar": None,
                    "rollovers_during_event": 0, "error": "",
                },
                timeline_entry=("perception_empty", label, "consumed_empty", {"event_id": event_id}),
            )
            return {"ok": True, "paused": False, "event_id": event_id, "tokens": 0, "spikes": 0, "rollovers": 0}

        if ev_row.get("pending_acc_json"):
            pa = json.loads(ev_row["pending_acc_json"])
            acc = CenteredEpisodeAccumulator(self.snn.cfg.n_neurons, self.backend.hidden_size)
            acc.sum_raw_phi = np.asarray(pa["sum_raw_phi"], dtype=np.float64)
            acc.sum_h = np.asarray(pa["sum_h"], dtype=np.float64)
            acc.count = int(pa["count"])
            acc.spikes = int(pa["spikes"])
        else:
            acc = CenteredEpisodeAccumulator(self.snn.cfg.n_neurons, self.backend.hidden_size)

        if ev_row.get("pending_mod_blob") is not None:
            mod_v = np.frombuffer(ev_row["pending_mod_blob"], dtype=np.float64).copy()
            mod_nbar = float(ev_row["pending_mod_nbar"] or 0.0)
        elif external_pending_mod is not None and external_pending_mod.get("v_read") is not None:
            mod_v = np.asarray(external_pending_mod["v_read"], dtype=np.float64).copy()
            mod_nbar = float(external_pending_mod.get("nbar") or 0.0)
        elif consumed == 0 and is_logical_event_start and bool(self.cfg["enable_layer18_mod"]):
            mv, _s = read_centered_delta(self.assoc.m_mat, self.snn)
            if float(np.linalg.norm(mv)) > 1e-12:
                mod_v = mv.copy()
                mod_nbar = float(self.assoc.nbar)
            else:
                mod_v = None
                mod_nbar = 0.0
        else:
            mod_v = None
            mod_nbar = 0.0

        token_ids_json = json.dumps(ids)
        step_cap = max(1, min(self._chunk_size, self._model_max_ctx))
        t0 = time.monotonic()

        while consumed < total_toks:
            sig = self._check_external_signal(deadline_mono)
            if sig is None and external_interrupt_cb is not None:
                sig = external_interrupt_cb(consumed)
            if sig is not None:
                self.total_wall_sec += time.monotonic() - t0
                self.run_state = sig
                self._checkpoint(
                    event_update={
                        "event_id": event_id,
                        "total_tokens": total_toks,
                        "consumed_tokens": consumed,
                        "status": "in_progress",
                        "token_ids_json": token_ids_json,
                        "pending_acc_json": json.dumps({
                            "sum_raw_phi": acc.sum_raw_phi.tolist(),
                            "sum_h": acc.sum_h.tolist(),
                            "count": acc.count,
                            "spikes": acc.spikes,
                        }),
                        "pending_mod_blob": None if mod_v is None else np.asarray(mod_v, dtype=np.float64).tobytes(),
                        "pending_mod_nbar": mod_nbar if mod_v is not None else None,
                        "rollovers_during_event": rollovers_here,
                        "error": "",
                    },
                    timeline_entry=(
                        "perception_paused",
                        label,
                        sig,
                        {"event_id": event_id, "consumed_tokens": consumed, "total_tokens": total_toks},
                    ),
                )
                return {"ok": False, "paused": True, "pause_reason": sig, "event_id": event_id, "consumed_tokens": consumed, "total_tokens": total_toks}

            take = min(total_toks - consumed, step_cap)
            ev_upd_pre_roll = {
                "event_id": event_id,
                "total_tokens": total_toks,
                "consumed_tokens": consumed,
                "status": "in_progress",
                "token_ids_json": token_ids_json,
                "pending_acc_json": json.dumps({
                    "sum_raw_phi": acc.sum_raw_phi.tolist(),
                    "sum_h": acc.sum_h.tolist(),
                    "count": acc.count,
                    "spikes": acc.spikes,
                }),
                "pending_mod_blob": None if mod_v is None else np.asarray(mod_v, dtype=np.float64).tobytes(),
                "pending_mod_nbar": mod_nbar if mod_v is not None else None,
                "rollovers_during_event": rollovers_here,
                "error": "",
            }
            rollovers_here += self._evict_for_capacity(take, event_update_override=ev_upd_pre_roll)
            sub = ids[consumed : consumed + take]
            is_final_chunk = (consumed + take) >= total_toks
            mod_schedule = (
                {len(sub) - 1: (mod_v, mod_nbar)}
                if (is_final_chunk and is_logical_event_end and mod_v is not None)
                else None
            )

            def _on_h(h: np.ndarray, _pos: int) -> None:
                u = project_hidden(h, self.maps)
                rr = self.snn.step(u=u, noise=None, plastic=True)
                acc.add(h, self.snn, rr.spike_count)

            self.past_kv, self.last_logits, applied_mods = forward_tokens_chunked(
                self.backend,
                sub,
                past_kv=self.past_kv,
                chunk_size=take,
                on_token_hidden=_on_h,
                mod_schedule=mod_schedule,
            )
            new_mod_row = None
            if applied_mods:
                am = applied_mods[-1]
                abs_pos = self.context_start_abs_pos + len(self.active_context_ids) + int(am["rel_pos"])
                new_mod_row = {**am, "abs_pos": abs_pos, "source_label": f"{label}:{event_id}"}

            self.active_context_ids.extend(sub)
            self.total_tokens_perceived += len(sub)
            consumed += len(sub)
            self.run_state = "clean_idle"

            if not is_final_chunk:
                self._checkpoint(
                    event_update={
                        "event_id": event_id,
                        "total_tokens": total_toks,
                        "consumed_tokens": consumed,
                        "status": "in_progress",
                        "token_ids_json": token_ids_json,
                        "pending_acc_json": json.dumps({
                            "sum_raw_phi": acc.sum_raw_phi.tolist(),
                            "sum_h": acc.sum_h.tolist(),
                            "count": acc.count,
                            "spikes": acc.spikes,
                        }),
                        "pending_mod_blob": None if mod_v is None else np.asarray(mod_v, dtype=np.float64).tobytes(),
                        "pending_mod_nbar": mod_nbar if mod_v is not None else None,
                        "rollovers_during_event": rollovers_here,
                        "error": "",
                    },
                    new_modulation=new_mod_row,
                )
            else:
                acc_out: dict[str, Any] | None = None
                assoc_wrote = False
                if defer_assoc_writeback:
                    # Merge into caller's group accumulator without writing a duplicate assoc episode!
                    merged = CenteredEpisodeAccumulator(self.snn.cfg.n_neurons, self.backend.hidden_size)
                    if external_group_acc and int(external_group_acc.get("count") or 0) > 0:
                        merged.sum_raw_phi = np.asarray(external_group_acc["sum_raw_phi"], dtype=np.float64) + acc.sum_raw_phi
                        merged.sum_h = np.asarray(external_group_acc["sum_h"], dtype=np.float64) + acc.sum_h
                        merged.count = int(external_group_acc["count"]) + acc.count
                        merged.spikes = int(external_group_acc.get("spikes") or 0) + acc.spikes
                    else:
                        merged.sum_raw_phi = acc.sum_raw_phi.copy()
                        merged.sum_h = acc.sum_h.copy()
                        merged.count = int(acc.count)
                        merged.spikes = int(acc.spikes)
                    acc_out = {
                        "sum_raw_phi": merged.sum_raw_phi.tolist(),
                        "sum_h": merged.sum_h.tolist(),
                        "count": int(merged.count),
                        "spikes": int(merged.spikes),
                    }
                else:
                    if external_group_acc and int(external_group_acc.get("count") or 0) > 0:
                        acc.sum_raw_phi = acc.sum_raw_phi + np.asarray(external_group_acc["sum_raw_phi"], dtype=np.float64)
                        acc.sum_h = acc.sum_h + np.asarray(external_group_acc["sum_h"], dtype=np.float64)
                        acc.count += int(external_group_acc["count"])
                        acc.spikes += int(external_group_acc.get("spikes") or 0)
                    a_raw, hbar = acc.finalize_raw()
                    self.assoc, wm = write_centered_delta(self.assoc, a_raw, hbar)
                    assoc_wrote = bool(wm.get("wrote", False))
                self.total_wall_sec += time.monotonic() - t0
                self._checkpoint(
                    event_update={
                        "event_id": event_id,
                        "total_tokens": total_toks,
                        "consumed_tokens": consumed,
                        "status": "consumed",
                        "token_ids_json": token_ids_json,
                        "pending_acc_json": None,
                        "pending_mod_blob": None,
                        "pending_mod_nbar": None,
                        "rollovers_during_event": rollovers_here,
                        "error": "",
                    },
                    new_modulation=new_mod_row,
                    timeline_entry=(
                        "perception",
                        label,
                        "consumed_full",
                        {
                            "event_id": event_id,
                            "tokens": total_toks,
                            "spikes": acc.spikes,
                            "assoc_wrote": assoc_wrote,
                            "assoc_deferred_to_group_end": bool(defer_assoc_writeback),
                            "rollovers_during_event": rollovers_here,
                            "lossless_in_active_ctx": rollovers_here == 0,
                            "active_ctx_tokens": len(self.active_context_ids),
                            "context_start_abs_pos": self.context_start_abs_pos,
                            "context_end_abs_pos": self.context_start_abs_pos + len(self.active_context_ids),
                            "input_span_start_abs_pos": self.context_start_abs_pos + len(self.active_context_ids) - total_toks,
                            "input_span_end_abs_pos": self.context_start_abs_pos + len(self.active_context_ids),
                            "mod_applied": new_mod_row is not None,
                            "mod_abs_pos": None if new_mod_row is None else new_mod_row["abs_pos"],
                            "mod_effective_delta_norm": 0.0 if new_mod_row is None else new_mod_row["effective_delta_norm"],
                            "mod_changed_values": 0 if new_mod_row is None else new_mod_row["changed_values"],
                            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
                        },
                    ),
                )
        return {
            "ok": True,
            "paused": False,
            "event_id": event_id,
            "label": label,
            "tokens": total_toks,
            "spikes": acc.spikes,
            "rollovers": rollovers_here,
            "lossless_in_active_ctx": rollovers_here == 0,
            "deferred_acc": acc_out if defer_assoc_writeback else None,
            "deferred_mod": (
                {"v_read": mod_v.tolist(), "nbar": float(mod_nbar)}
                if (not is_logical_event_end and mod_v is not None)
                else None
            ),
        }

    def perceive_external_text(
        self,
        text: str,
        *,
        label: str = "external_event",
        event_id: str | None = None,
        precomputed_token_ids: list[int] | None = None,
        **kw: Any,
    ) -> dict[str, Any]:
        """Convenience wrapper that enqueues into `external_events` first so receipts stay durable."""
        eid = event_id or f"inline_{int(time.time() * 1000)}_{hashlib.sha256(text.encode('utf-8')).hexdigest()[:10]}"
        self.store.enqueue_event(event_id=eid, text=text, label=label, source_file="direct_api")
        row = self.store.conn.execute("SELECT * FROM external_events WHERE event_id=?", (eid,)).fetchone()
        if row is None:
            if not isinstance(text, str) or not text.strip():
                return {"ok": True, "paused": False, "event_id": eid, "tokens": 0, "spikes": 0, "rollovers": 0, "skipped_empty_text": True}
            raise RuntimeError(f"enqueue_event_failed:{eid}")
        if precomputed_token_ids is not None and not row["token_ids_json"]:
            self.store.conn.execute(
                "UPDATE external_events SET total_tokens=?, token_ids_json=? WHERE event_id=?",
                (len(precomputed_token_ids), json.dumps([int(x) for x in precomputed_token_ids]), eid),
            )
            row = self.store.conn.execute("SELECT * FROM external_events WHERE event_id=?", (eid,)).fetchone()
            assert row is not None
        return self.perceive_external_event_row(dict(row), precomputed_token_ids=precomputed_token_ids, **kw)

    def record_deferred_mod_tail_closure(
        self,
        *,
        group_id: str,
        deferred_mod: dict[str, Any],
        reason: str = "tail_retracted_no_refeed",
    ) -> dict[str, Any]:
        """Honestly record closure of an unapplied deferred Layer-18 modulation after tail retraction."""
        v_raw = deferred_mod.get("v_read")
        v_norm = float(np.linalg.norm(np.asarray(v_raw, dtype=np.float64))) if v_raw is not None else 0.0
        nbar = float(deferred_mod.get("nbar") or 0.0)
        info = {
            "group_id": str(group_id),
            "applied_in_forward": False,
            "reason": str(reason),
            "v_norm": round(v_norm, 8),
            "nbar": round(nbar, 8),
            "phantom_forward_run": False,
        }
        self._checkpoint(timeline_entry=("group_tail_retract_mod_closure", str(group_id), str(reason), info))
        return info

    def decide_opportunity(self, *, spikes: int, is_post_event: bool) -> dict[str, Any]:
        gate = evaluate_opportunity_gate(
            spikes=spikes,
            snn=self.snn,
            assoc=self.assoc,
            gate_rng=self.gate_rng,
            is_post_event=is_post_event,
            event_p_cap=float(self.cfg["gate_event_p_cap"]),
            quiet_p_cap=float(self.cfg["gate_quiet_p_cap"]),
        )
        if not gate["gate_opened"]:
            self._checkpoint(
                timeline_entry=(
                    "gate_closed",
                    gate["decision_source"],
                    "no_call",
                    gate,
                )
            )
        return gate

    def step_quiet_and_decide(self, *, snn_steps: int = 1) -> dict[str, Any]:
        """Content-free background SNN evolution + non-forced opportunity gate (no text, no KV touch)."""
        total_spikes = 0
        sigma = float(self.cfg["noise_sigma"])
        for _ in range(max(1, int(snn_steps))):
            self.assoc.decay_silent(0.999)
            noise = self.noise_rng.normal(0.0, sigma, size=self.snn.cfg.n_neurons) if sigma > 0.0 else None
            res = self.snn.step(u=None, noise=noise, plastic=True)
            total_spikes += int(res.spike_count)
        return self.decide_opportunity(spikes=total_spikes, is_post_event=False)

    def _pending_context_anchor(self) -> dict[str, Any]:
        tail = self.active_context_ids[-16:]
        return {
            "ctx_start_abs_pos_at_save": int(self.context_start_abs_pos),
            "active_ctx_len_at_save": int(len(self.active_context_ids)),
            "active_ctx_tail_sha256": hashlib.sha256(json.dumps(tail).encode("utf-8")).hexdigest(),
            "total_tokens_generated_at_save": int(self.total_tokens_generated),
        }

    def generate_until_eos_or_boundary(
        self,
        *,
        decision_source: str,
        deadline_mono: float | None = None,
        external_interrupt_cb: Callable[[int], str | None] | None = None,
    ) -> dict[str, Any]:
        """Continue seamlessly in live KV until native EOS or real pause/stop/machine boundary.

        Private prose is NEVER scanned for commands/envelopes and NEVER executes actions.
        """
        if self.last_logits is None:
            self._checkpoint(timeline_entry=("skip_empty_ctx", decision_source, "cannot_generate_empty_context", {}))
            return {"status": "skipped_empty_context", "finish_reason": "no_context", "output_token_ids": []}

        t0 = time.monotonic()
        resumed = self.pending_gen is not None
        if resumed:
            pg = self.pending_gen
            # Refuse mixing stale pending_gen with a drifted/rolled context or counter!
            cur_anchor = self._pending_context_anchor()
            if "ctx_start_abs_pos_at_save" in pg and int(pg["ctx_start_abs_pos_at_save"]) != cur_anchor["ctx_start_abs_pos_at_save"]:
                raise RuntimeError("pending_gen_context_mismatch:ctx_start_abs_pos")
            if "active_ctx_len_at_save" in pg and int(pg["active_ctx_len_at_save"]) != cur_anchor["active_ctx_len_at_save"]:
                raise RuntimeError("pending_gen_context_mismatch:active_ctx_len")
            if "active_ctx_tail_sha256" in pg and str(pg["active_ctx_tail_sha256"]) != cur_anchor["active_ctx_tail_sha256"]:
                raise RuntimeError("pending_gen_context_mismatch:active_ctx_tail_sha256")
            if "total_tokens_generated_at_save" in pg and int(pg["total_tokens_generated_at_save"]) != cur_anchor["total_tokens_generated_at_save"]:
                raise RuntimeError("pending_gen_context_mismatch:total_tokens_generated")
            gen_seq = int(pg["gen_seq"])
            started_utc = str(pg["started_utc"])
            eff_source = str(pg["decision_source"])
            prefix_len = int(pg["prefix_len_tokens"])
            gen_ids: list[int] = [int(x) for x in pg["emitted_token_ids"]]
            prior_elapsed = float(pg.get("elapsed_sec", 0.0))
            prior_rollovers = int(pg.get("rolled_over_mid_gen", 0))
            hook_meta = dict(pg.get("hook", {}))
            acc_g = CenteredEpisodeAccumulator(self.snn.cfg.n_neurons, self.backend.hidden_size)
            if pg.get("acc_sum_raw_phi") is not None:
                acc_g.sum_raw_phi = np.asarray(pg["acc_sum_raw_phi"], dtype=np.float64)
                acc_g.sum_h = np.asarray(pg["acc_sum_h"], dtype=np.float64)
                acc_g.count = int(pg["acc_count"])
                acc_g.spikes = int(pg["acc_spikes"])
        else:
            gen_seq = self.next_gen_seq
            started_utc = utc_now()
            eff_source = decision_source
            prefix_len = len(self.active_context_ids)
            gen_ids = []
            prior_elapsed = 0.0
            prior_rollovers = 0
            hook_meta = {"mod_hook_calls": 0, "resumed": False}
            acc_g = CenteredEpisodeAccumulator(self.snn.cfg.n_neurons, self.backend.hidden_size)

        temp = float(self.cfg["temperature"])
        top_p = float(self.cfg["top_p"])
        rep_pen = float(self.cfg["repetition_penalty"])
        keep_eos = bool(self.cfg["keep_eos_in_context"])
        finish_reason = "eos"
        rolled_over_mid_gen = prior_rollovers
        evicted_mods_total = int(self.pending_gen.get("evicted_mods_mid_gen", 0)) if isinstance(self.pending_gen, dict) else 0

        def _build_pending(reason: str, *, auto_retry_allowed: bool, fault_error: str = "", extra_evicted: int = 0) -> dict[str, Any]:
            elapsed = prior_elapsed + (time.monotonic() - t0)
            ev_tot = evicted_mods_total + int(extra_evicted)
            lossy_bp = bool(rolled_over_mid_gen > 0 or ev_tot > 0 or bool(fault_error))
            return {
                "gen_seq": gen_seq,
                "started_utc": started_utc,
                "decision_source": eff_source,
                "prefix_len_tokens": prefix_len,
                "emitted_token_ids": list(gen_ids),
                "elapsed_sec": elapsed,
                "pause_reason": reason,
                "matched_stop_token_id": None,
                "stop_source": reason,
                "forced_stop": True,
                "auto_retry_allowed": bool(auto_retry_allowed),
                "fault_error": fault_error,
                "rolled_over_mid_gen": rolled_over_mid_gen,
                "evicted_mods_mid_gen": ev_tot,
                "non_equivalent_breakpoint": lossy_bp,
                "hook": dict(hook_meta),
                "acc_sum_raw_phi": acc_g.sum_raw_phi.tolist(),
                "acc_sum_h": acc_g.sum_h.tolist(),
                "acc_count": acc_g.count,
                "acc_spikes": acc_g.spikes,
                **self._pending_context_anchor(),
            }

        def _persist_pending(reason: str) -> dict[str, Any]:
            self.total_wall_sec += time.monotonic() - t0
            self.pending_gen = _build_pending(reason, auto_retry_allowed=True)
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
                        "stop_source": reason,
                        "forced_stop": True,
                        "rolled_over_mid_gen": rolled_over_mid_gen,
                        "non_equivalent_breakpoint": bool(self.pending_gen["non_equivalent_breakpoint"]),
                    },
                )
            )
            return {
                "gen_seq": gen_seq,
                "status": reason,
                "finish_reason": reason,
                "stop_source": reason,
                "forced_stop": True,
                "matched_stop_token_id": None,
                "eos_token_id_matched": False,
                "stop_token_ids_snapshot": sorted(int(x) for x in self._stop_set),
                "decision_source": eff_source,
                "resumed_from_pause": resumed,
                "output_token_ids": list(gen_ids),
                "writeback_count": acc_g.count,
                "rolled_over_mid_gen": rolled_over_mid_gen,
            }

        matched_stop_token_id: int | None = None
        stop_source = "unknown"
        forced_stop = False
        stop_ids_snap = sorted(int(x) for x in self._stop_set)
        step_snn_snap: dict[str, np.ndarray] | None = None
        step_acc_snap: tuple[np.ndarray, np.ndarray, int, int] | None = None
        step_decode_rng_snap: dict[str, Any] | None = None
        step_gen_len = len(gen_ids)
        step_ctx_snap: list[int] | None = None
        step_ctx_start = self.context_start_abs_pos
        step_tot_gen = self.total_tokens_generated
        rollover_committed_this_step = False
        try:
            while True:
                sig = self._check_external_signal(deadline_mono)
                if sig is None and external_interrupt_cb is not None:
                    sig = external_interrupt_cb(len(gen_ids))
                if sig is not None:
                    return _persist_pending(sig)

                step_snn_snap = {k: v.copy() for k, v in self.snn.state_arrays().items()}
                step_acc_snap = (acc_g.sum_raw_phi.copy(), acc_g.sum_h.copy(), acc_g.count, acc_g.spikes)
                step_decode_rng_snap = json.loads(json.dumps(self.decode_rng.bit_generator.state))
                step_gen_len = len(gen_ids)
                step_ctx_snap = list(self.active_context_ids)
                step_ctx_start = self.context_start_abs_pos
                step_tot_gen = self.total_tokens_generated
                rollover_committed_this_step = False

                if len(self.active_context_ids) + 1 > self._model_max_ctx:
                    def _sync_roll_pg(ev_mods: int) -> dict[str, Any]:
                        nonlocal evicted_mods_total, rolled_over_mid_gen
                        evicted_mods_total += int(ev_mods)
                        rolled_over_mid_gen += 1
                        return _build_pending("rollover_checkpoint_in_progress", auto_retry_allowed=True)

                    rollover_committed_this_step = True
                    self._evict_for_capacity(1, pending_gen_sync_fn=_sync_roll_pg)
                    # Rollover succeeded; keep rolled context & refresh step rollback anchor for token forward!
                    step_ctx_snap = list(self.active_context_ids)
                    step_ctx_start = self.context_start_abs_pos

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
                    matched_stop_token_id = int(tok)
                    stop_source = "tokenizer_eos_token_id"
                    forced_stop = False
                    if keep_eos:
                        if len(self.active_context_ids) + 1 > self._model_max_ctx:
                            def _sync_eos_roll_pg(ev_mods: int) -> dict[str, Any]:
                                nonlocal evicted_mods_total, rolled_over_mid_gen
                                evicted_mods_total += int(ev_mods)
                                rolled_over_mid_gen += 1
                                return _build_pending("rollover_checkpoint_in_progress", auto_retry_allowed=True)

                            rollover_committed_this_step = True
                            self._evict_for_capacity(1, pending_gen_sync_fn=_sync_eos_roll_pg)
                        self.past_kv, self.last_logits, _ = forward_tokens_chunked(
                            self.backend, [tok], past_kv=self.past_kv, chunk_size=1, on_token_hidden=None
                        )
                        self.active_context_ids.append(tok)
                    break

                def _on_gen_h(h: np.ndarray, _pos: int) -> None:
                    u = project_hidden(h, self.maps)
                    rr = self.snn.step(u=u, noise=None, plastic=True)
                    acc_g.add(h, self.snn, rr.spike_count)

                self.past_kv, self.last_logits, _ = forward_tokens_chunked(
                    self.backend, [tok], past_kv=self.past_kv, chunk_size=1, on_token_hidden=_on_gen_h
                )
                gen_ids.append(tok)
                self.active_context_ids.append(tok)
                self.total_tokens_generated += 1

        except KeyboardInterrupt:
            if step_snn_snap is not None and step_acc_snap is not None and step_decode_rng_snap is not None and step_ctx_snap is not None:
                self.snn = _snn_from_arrays(self.proto.snn, self.proto.seeds.snn_init, step_snn_snap)
                acc_g.sum_raw_phi, acc_g.sum_h, acc_g.count, acc_g.spikes = step_acc_snap
                self.decode_rng.bit_generator.state = step_decode_rng_snap
                gen_ids = gen_ids[:step_gen_len]
                self.active_context_ids = list(step_ctx_snap)
                self.context_start_abs_pos = step_ctx_start
                self.total_tokens_generated = step_tot_gen
            return _persist_pending("paused_by_user")
        except Exception as exc:
            # Roll back partially mutated in-memory token step so DB commits ONE exact consistent point!
            if step_snn_snap is not None and step_acc_snap is not None and step_decode_rng_snap is not None:
                self.snn = _snn_from_arrays(self.proto.snn, self.proto.seeds.snn_init, step_snn_snap)
                acc_g.sum_raw_phi, acc_g.sum_h, acc_g.count, acc_g.spikes = step_acc_snap
                self.decode_rng.bit_generator.state = step_decode_rng_snap
                gen_ids = gen_ids[:step_gen_len]
                self.total_tokens_generated = step_tot_gen
                if not rollover_committed_this_step and step_ctx_snap is not None:
                    self.active_context_ids = list(step_ctx_snap)
                    self.context_start_abs_pos = step_ctx_start
            if rollover_committed_this_step:
                self.past_kv = None
                self.last_logits = None
            self.total_wall_sec += time.monotonic() - t0
            self.run_state = "failed_halted"
            self.pending_gen = _build_pending(
                "failed_halted",
                auto_retry_allowed=False,
                fault_error=f"{type(exc).__name__}: {exc}",
            )
            self._checkpoint(
                timeline_entry=(
                    "generation_error",
                    eff_source,
                    "failed_halted",
                    {
                        "gen_seq": gen_seq,
                        "error": f"{type(exc).__name__}: {exc}",
                        "tokens_before_error": len(gen_ids),
                        "rolled_over_mid_gen": rolled_over_mid_gen,
                        "rollover_committed_this_step": rollover_committed_this_step,
                        "non_equivalent_breakpoint": bool(self.pending_gen["non_equivalent_breakpoint"]),
                        "auto_retry_allowed": False,
                        "ctx_start_abs_pos": self.context_start_abs_pos,
                        "active_ctx_len": len(self.active_context_ids),
                    },
                )
            )
            raise

        if acc_g.count > 0:
            ag_raw, hbar_g = acc_g.finalize_raw()
            self.assoc, _wm_g = write_centered_delta(self.assoc, ag_raw, hbar_g)

        raw_out = self.backend.decode_tokens(gen_ids)
        elapsed = prior_elapsed + (time.monotonic() - t0)
        self.total_wall_sec += time.monotonic() - t0

        # STRICT SEPARATION: private prose is NEVER parsed or executed as an authorized action!
        ch_status = "private_only"
        ch_reason = "private_prose_never_authorizes_action"

        self.pending_gen = None
        self.next_gen_seq = gen_seq + 1
        self.run_state = "clean_idle"
        finished_utc = utc_now()
        hook_meta["writeback_count"] = acc_g.count
        hook_meta["rolled_over_mid_gen"] = rolled_over_mid_gen
        hook_meta["private_prose_authorizes_action"] = False
        hook_meta["matched_stop_token_id"] = matched_stop_token_id
        hook_meta["stop_source"] = stop_source
        hook_meta["forced_stop"] = forced_stop
        hook_meta["eos_token_id_matched"] = bool(
            matched_stop_token_id is not None and matched_stop_token_id in self._stop_set and not forced_stop
        )
        hook_meta["stop_token_ids_snapshot"] = stop_ids_snap
        hook_meta["run_id"] = str(self.run_id)
        if self.run_genesis_nonce:
            hook_meta["run_genesis_nonce"] = str(self.run_genesis_nonce)
        if self.active_load_instance_id:
            hook_meta["load_instance_id"] = str(self.active_load_instance_id)
        hook_meta["zero_token_eos_native"] = bool(
            len(gen_ids) == 0
            and finish_reason == "eos"
            and matched_stop_token_id is not None
            and matched_stop_token_id in self._stop_set
            and not forced_stop
        )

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
                raw_out,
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
                    "matched_stop_token_id": matched_stop_token_id,
                    "stop_source": stop_source,
                    "forced_stop": forced_stop,
                },
            ),
        )
        return {
            "gen_seq": gen_seq,
            "status": "direct_eos" if len(gen_ids) == 0 else "completed_eos",
            "finish_reason": finish_reason,
            "stop_source": stop_source,
            "forced_stop": forced_stop,
            "matched_stop_token_id": matched_stop_token_id,
            "eos_token_id_matched": bool(hook_meta["eos_token_id_matched"]),
            "stop_token_ids_snapshot": stop_ids_snap,
            "decision_source": eff_source,
            "resumed_from_pause": resumed,
            "output_token_ids": gen_ids,
            "output_text": raw_out,
            "channel_status": ch_status,
            "channel_reason": ch_reason,
            "writeback_count": acc_g.count,
            "elapsed_sec": elapsed,
            "rolled_over_mid_gen": rolled_over_mid_gen,
        }
