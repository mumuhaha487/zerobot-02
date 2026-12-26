"""Real dual-process stop-read & resume-read worker (14 r11).

Unlike r10's `_r10_cross_proc_worker.py` (which pre-seeded SQL state and is retained read-only as a
state-reopen / cross-DB backfill scenario), this worker runs the REAL `IslandInternetRuntime`,
`FreeLifeStore`, `FreeLifeRunner`, `PlasticSNN`, `CenteredDeltaState`, `PCG64`, and
`forward_tokens_chunked` decision/perception/generation layers. ONLY the low-level torch compute
object (`tokenize_raw`, `decode_tokens`, `model.__call__`) is replaced by a deterministic no-model
fixture so zero real weights are loaded.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
R14_ROOT = PKG.parent
FREE_ROOT = R14_ROOT / "island_free_life"
SNN_ROOT = R14_ROOT / "snn_reentry"
for _p in (str(PKG), str(R14_ROOT), str(FREE_ROOT), str(SNN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from free_engine import FreeLifeRunner, FreeLifeStore, SAMPLING_NATIVE, make_free_config, _assoc_to_arrays  # type: ignore
from reentry.mapping import build_shared_maps  # type: ignore
from reentry.protocol import load_protocol  # type: ignore
from reentry.snn import PlasticSNN  # type: ignore
from runtime import IslandInternetRuntime  # type: ignore
from scene_memory import CenteredDeltaState  # type: ignore
from web_fetcher import compute_text_diff  # type: ignore


def _arr_sha(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]


class _MockLayer(torch.nn.Module):
    def forward(self, hidden_states):
        return (hidden_states,)


class _MockModel:
    def __init__(self, layers, hidden_size: int, chunk_log: list[list[int]], on_chunk_cb=None):
        self.layers = layers
        self.hidden_size = hidden_size
        self.chunk_log = chunk_log
        self.on_chunk_cb = on_chunk_cb
        self.calls = 0

    def __call__(self, input_ids, past_key_values=None, use_cache=True):
        seq = int(input_ids.shape[1])
        ids = [int(x) for x in input_ids[0].tolist()]
        self.chunk_log.append(ids)
        self.calls += 1
        if self.on_chunk_cb is not None:
            self.on_chunk_cb(self.calls, ids)
        prev = 0 if past_key_values is None else int(past_key_values["len"])
        h = torch.zeros((1, seq, self.hidden_size), dtype=torch.float32)
        for i, tok in enumerate(ids):
            h[0, i, :] = 0.15 + 0.01 * ((tok + i) % 13)
        self.layers[0](h)
        logits = torch.zeros((1, seq, 32), dtype=torch.float32)
        logits[0, -1, 2] = 10.0  # EOS token when called for generation

        class _Out:
            pass

        o = _Out()
        o.past_key_values = {"len": prev + seq}
        o.logits = logits
        return o


class _ModelFreeComputeBackend:
    """Replaces ONLY low-level tensor/token math; never alters runtime/runner decisions."""

    backend_kind = "test_stub_r11_real_dual_proc"
    is_formal = False
    layer_index = 0
    model_max_ctx = 64
    stop_token_ids = (2,)
    torch = torch
    device = torch.device("cpu")

    def __init__(self, cache_dir: Path, hidden_size: int, on_chunk_cb=None) -> None:
        self.hidden_size = hidden_size
        self.cache_root = cache_dir.resolve() / "_hf_cache"
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self._hf_home = str(self.cache_root / "_hf_home")
        self.chunk_log: list[list[int]] = []
        self.kv_rebuild_chunks: list[list[int]] = []
        self.in_kv_rebuild = False
        self.layers = [_MockLayer()]
        self.model = _MockModel(self.layers, hidden_size, self.chunk_log, on_chunk_cb=on_chunk_cb)

    def identity(self) -> dict[str, Any]:
        return {
            "backend_kind": self.backend_kind,
            "is_formal": False,
            "hidden_size": self.hidden_size,
            "offline_env": {"HF_HOME": self._hf_home},
        }

    def tokenize_raw(self, text: str) -> list[int]:
        return [3 + (ord(ch) % 25) for ch in text] or [3]

    def decode_tokens(self, ids: list[int]) -> str:
        return "".join(chr(97 + (int(i) % 20)) for i in ids)


def _attach_with_chunk_size(rt: IslandInternetRuntime, backend: _ModelFreeComputeBackend, *, chunk_size: int = 4) -> dict[str, Any]:
    rt.subject_dir.mkdir(parents=True, exist_ok=True)
    proto = load_protocol()
    maps = build_shared_maps(hidden_dim=backend.hidden_size, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)
    cfg = make_free_config(
        backend_kind=backend.backend_kind,
        sampling_mode=SAMPLING_NATIVE,
        model_max_ctx=backend.model_max_ctx,
        chunk_size=chunk_size,
        layer_index=0,
        proto=proto,
        maps=maps,
        enable_layer18_mod=True,
        decode_seed=141101,
        noise_seed=141102,
        gate_seed=141103,
    )
    ident = backend.identity()
    fstore = FreeLifeStore(rt.subject_dir)
    if fstore.exists_db():
        st = fstore.open_for_resume(
            expected_backend_kind=backend.backend_kind,
            expected_is_formal=False,
            expected_identity=ident,
            expected_config=cfg,
        )
        mode = "resumed"
    else:
        snn = PlasticSNN(proto.snn, proto.seeds.snn_init)
        assoc = CenteredDeltaState.zeros(int(proto.snn.n_neurons), backend.hidden_size)
        st = fstore.init_new(
            run_id="r11_real_dual_proc",
            backend_kind=backend.backend_kind,
            is_formal=False,
            identity=ident,
            config=cfg,
            snn_arrays=snn.state_arrays(),
            assoc_arrays=_assoc_to_arrays(assoc),
            decode_rng_state=np.random.PCG64(141101).state,
            noise_rng_state=np.random.PCG64(141102).state,
            gate_rng_state=np.random.PCG64(141103).state,
        )
        mode = "created"
    rt._free_store = fstore
    rt._backend = backend
    orig_rebuild = FreeLifeRunner._rebuild_kv_exact

    def _logged_rebuild(self_r):
        before = len(backend.chunk_log)
        try:
            return orig_rebuild(self_r)
        finally:
            backend.kv_rebuild_chunks.extend(backend.chunk_log[before:])
            del backend.chunk_log[before:]

    FreeLifeRunner._rebuild_kv_exact = _logged_rebuild  # type: ignore[method-assign]
    try:
        rt._runner = FreeLifeRunner(fstore, backend, proto, maps, st)
    finally:
        FreeLifeRunner._rebuild_kv_exact = orig_rebuild  # type: ignore[method-assign]
    rt.store.set_state("backend_kind", backend.backend_kind)
    rt.store.set_state("is_formal", "0")
    rt.store.set_state("model_identity_json", json.dumps(ident, ensure_ascii=False))
    rt.store.set_state("subject_run_id", str(st["run_id"]))
    rt.store.set_state(
        "effective_seeds_json",
        json.dumps(
            {
                "decode_seed_init": int(cfg["decode_seed_init"]),
                "noise_seed_init": int(cfg["noise_seed_init"]),
                "gate_seed_init": int(cfg["gate_seed_init"]),
            }
        ),
    )
    return {"mode": mode, "run_id": str(st["run_id"])}


def _snapshot_subject(rt: IslandInternetRuntime) -> dict[str, Any]:
    rn = rt._runner
    assert rn is not None and rt._free_store is not None
    gate_closed_n = int(rt._free_store.conn.execute("SELECT COUNT(*) FROM timeline WHERE event_kind='gate_closed'").fetchone()[0])
    gen_n = int(rt.store.conn.execute("SELECT COUNT(*) FROM model_outputs").fetchone()[0])
    utt_n = int(rt._free_store.conn.execute("SELECT COUNT(*) FROM utterances").fetchone()[0])
    ext_rows = [
        {"event_id": str(r["event_id"]), "status": str(r["status"]), "consumed_tokens": int(r["consumed_tokens"] or 0), "total_tokens": int(r["total_tokens"] or 0)}
        for r in rt._free_store.conn.execute("SELECT event_id, status, consumed_tokens, total_tokens FROM external_events ORDER BY seq ASC").fetchall()
    ]
    pq_rows = [
        {
            "exp_id": int(r["original_exp_id"]),
            "status": str(r["status"]),
            "consumed_tokens": int(r["consumed_tokens"] or 0),
            "total_tokens": r["total_tokens"],
            "span": [r["input_span_start_abs_pos"], r["input_span_end_abs_pos"]],
            "pause_reason": str(r["pause_reason"]),
        }
        for r in rt.store.conn.execute("SELECT * FROM pending_subject_queue ORDER BY original_exp_id ASC").fetchall()
    ]
    return {
        "context_start_abs_pos": int(rn.context_start_abs_pos),
        "active_context_ids": list(rn.active_context_ids),
        "total_tokens_perceived": int(rn.total_tokens_perceived),
        "total_tokens_generated": int(rn.total_tokens_generated),
        "w_rec_sha": _arr_sha(rn.snn.w_rec),
        "v_mem_sha": _arr_sha(rn.snn.v_mem),
        "m_mat_sha": _arr_sha(rn.assoc.m_mat),
        "nbar": float(rn.assoc.nbar),
        "episodes_written": int(rn.assoc.episodes_written),
        "decode_rng": rn.decode_rng.bit_generator.state,
        "noise_rng": rn.noise_rng.bit_generator.state,
        "gate_rng": rn.gate_rng.bit_generator.state,
        "exp_token_spans": list(rt._exp_token_spans),
        "gate_closed_count": gate_closed_n,
        "model_outputs_count": gen_n,
        "utterances_count": utt_n,
        "decision_invocations": gate_closed_n + utt_n,
        "external_events": ext_rows,
        "pending_queue": pq_rows,
        "pause_requested": rt.store.get_state("pause_requested", "0"),
        "stop_requested": rt.store.get_state("stop_requested", "0"),
    }


def _feed_page(rt: IslandInternetRuntime, title: str, text: str, url: str) -> dict[str, Any]:
    diff_s, diff_sum = compute_text_diff(None, text)
    return rt._record_and_optionally_perceive(
        lane="subject",
        action_kind="open_url",
        snap_id=None,
        snap={"diff_status": diff_s, "diff_summary": diff_sum},
        url=url,
        title=title,
        full_text=text,
        scroll_offset=0,
        viewport_chars=100,
        selected={"url": url, "title": title},
        unselected_candidates=[],
        note="r11_real_dp",
        per_gen_wall_sec=30.0,
    )


def main() -> int:
    mode = sys.argv[1]  # uninterrupted | direct_p1 | direct_p2 | queue_p1 | queue_p2
    out_dir = Path(sys.argv[2]).resolve()
    with_new_event = (len(sys.argv) >= 4 and sys.argv[3] == "with_new_event")
    home = out_dir / "home"
    proto = load_protocol()
    hdim = max(64, int(proto.snn.n_input_features))
    text_a = "ABCDEFGHIJ"  # "来源：甲\nABCDEFGHIJ" -> 15 tokens -> 4 chunks (4+4+4+3)
    text_b = "123456"      # new event arriving while paused

    rt = IslandInternetRuntime(home, rng_seed=1411999)
    pause_holder: dict[str, Any] = {"armed": False, "fired": False}

    def _pause_after_first_chunk(call_idx: int, _ids: list[int]) -> None:
        if pause_holder["armed"] and not pause_holder["fired"] and call_idx == 1:
            pause_holder["fired"] = True
            rt.request_pause()

    be = _ModelFreeComputeBackend(out_dir, hdim, on_chunk_cb=_pause_after_first_chunk)
    try:
        att = _attach_with_chunk_size(rt, be, chunk_size=4)
        # Keep gate deterministic & closed after perception so focus stays on exact single-decision receipt + feedback!
        if mode == "uninterrupted":
            ev1 = _feed_page(rt, "甲", text_a, "https://www.tangshuang.net/r11a")
            if with_new_event:
                ev2 = _feed_page(rt, "乙", text_b, "https://www.tangshuang.net/r11b")
            else:
                ev2 = None
            res = {"mode": mode, "pid": os.getpid(), "attach": att, "chunks": be.chunk_log, "kv_rebuild_chunks": be.kv_rebuild_chunks, "ev1": ev1, "ev2": ev2, "snap": _snapshot_subject(rt)}
        elif mode == "direct_p1":
            pause_holder["armed"] = True
            ev1 = _feed_page(rt, "甲", text_a, "https://www.tangshuang.net/r11a")
            ev2 = _feed_page(rt, "乙", text_b, "https://www.tangshuang.net/r11b") if with_new_event else None
            res = {"mode": mode, "pid": os.getpid(), "attach": att, "chunks": be.chunk_log, "kv_rebuild_chunks": be.kv_rebuild_chunks, "ev1": ev1, "ev2": ev2, "snap": _snapshot_subject(rt)}
        elif mode == "direct_p2":
            assert att["mode"] == "resumed"
            # Verify pause persists across restart before explicit clear_pause!
            blocked = rt.drain_pending_subject_queue()
            assert blocked["status"] == "blocked_by_user_control:pause", blocked
            rt.clear_pause()
            ev2 = None
            # r12 contract update (r11 duplicate-feed original frozen verbatim in audit_r12_14/frozen_r11_backup):
            # page B already arrived once during p1 and was queued while paused; do not submit it a second time.
            qd = rt.drain_pending_subject_queue()
            res = {"mode": mode, "pid": os.getpid(), "attach": att, "blocked_while_paused": blocked, "ev2": ev2, "qd": qd, "chunks": be.chunk_log, "kv_rebuild_chunks": be.kv_rebuild_chunks, "snap": _snapshot_subject(rt)}
        elif mode == "queue_p1":
            # Enqueue event A legitimately via pending_subject_queue (as if behind pending_gen), then start draining and pause mid-read!
            eid_a = rt.store.record_experience(
                lane="subject", action_kind="open_url", snapshot_id=None,
                url="https://www.tangshuang.net/r11q", title="甲",
                scroll_offset=0, viewport_chars=len(text_a), total_chars=len(text_a), visible_text=text_a,
                selected={"url": "https://www.tangshuang.net/r11q"}, unselected_candidates=[], change_status="new", diff_summary="",
                consumed_by_subject=False, note="r11_queue_p1",
            )
            rt.store.enqueue_pending_subject(original_exp_id=eid_a, action_kind="open_url", title="甲", perception_text=f"来源：甲\n{text_a}")
            pause_holder["armed"] = True
            qd1 = rt.drain_pending_subject_queue()
            ev2 = _feed_page(rt, "乙", text_b, "https://www.tangshuang.net/r11qb") if with_new_event else None
            res = {"mode": mode, "pid": os.getpid(), "attach": att, "qd1": qd1, "ev2": ev2, "chunks": be.chunk_log, "kv_rebuild_chunks": be.kv_rebuild_chunks, "snap": _snapshot_subject(rt)}
        elif mode == "queue_p2":
            assert att["mode"] == "resumed"
            blocked = rt.drain_pending_subject_queue()
            assert blocked["status"] == "blocked_by_user_control:pause", blocked
            rt.clear_pause()
            # r12 contract update (r11 duplicate-feed original frozen verbatim in audit_r12_14/frozen_r11_backup):
            # page B already arrived once during p1 and was queued while paused; do not submit it a second time.
            ev2 = None
            qd2 = rt.drain_pending_subject_queue()
            res = {"mode": mode, "pid": os.getpid(), "attach": att, "blocked_while_paused": blocked, "ev2": ev2, "qd2": qd2, "chunks": be.chunk_log, "kv_rebuild_chunks": be.kv_rebuild_chunks, "snap": _snapshot_subject(rt)}
        else:
            raise ValueError(mode)
        print(json.dumps(res, ensure_ascii=False))
        return 0
    finally:
        rt.close()


if __name__ == "__main__":
    raise SystemExit(main())
