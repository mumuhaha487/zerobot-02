"""Once-only arrival real dual-process worker (14 r12).

Unlike r11's `_r11_real_dual_proc_worker.py` (retained read-only; it fed page B in both P1 and P2),
here page B arrives EXACTLY ONCE during P1 while paused, stays queued with zero compute/RNG while
paused, and after explicit clear_pause/clear_stop in P2 with NO new input, resumes page A then
serves page B EXACTLY ONCE in original exp_id order (`[1, 2]`).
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

from free_engine import FreeLifeRunner, FreeLifeStore, SAMPLING_NATIVE, _assoc_to_arrays, make_free_config  # type: ignore
from reentry.mapping import build_shared_maps  # type: ignore
from reentry.protocol import load_protocol  # type: ignore
from reentry.snn import PlasticSNN  # type: ignore
from release_gate_r6 import compute_health_from_home  # type: ignore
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
        logits[0, -1, 2] = 10.0

        class _Out:
            pass

        o = _Out()
        o.past_key_values = {"len": prev + seq}
        o.logits = logits
        return o


class _OnceOnlyComputeBackend:
    backend_kind = "test_stub_r12_once_only"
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
        self.layers = [_MockLayer()]
        self.model = _MockModel(self.layers, hidden_size, self.chunk_log, on_chunk_cb=on_chunk_cb)

    def identity(self) -> dict[str, Any]:
        return {"backend_kind": self.backend_kind, "is_formal": False, "hidden_size": self.hidden_size, "offline_env": {"HF_HOME": self._hf_home}}

    def tokenize_raw(self, text: str) -> list[int]:
        return [3 + (ord(ch) % 25) for ch in text] or [3]

    def decode_tokens(self, ids: list[int]) -> str:
        return "".join(chr(97 + (int(i) % 20)) for i in ids)


def _attach(rt: IslandInternetRuntime, backend: _OnceOnlyComputeBackend, *, chunk_size: int = 4) -> dict[str, Any]:
    rt.subject_dir.mkdir(parents=True, exist_ok=True)
    proto = load_protocol()
    maps = build_shared_maps(hidden_dim=backend.hidden_size, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)
    cfg = make_free_config(
        backend_kind=backend.backend_kind, sampling_mode=SAMPLING_NATIVE,
        model_max_ctx=backend.model_max_ctx, chunk_size=chunk_size, layer_index=0,
        proto=proto, maps=maps, enable_layer18_mod=True,
        decode_seed=141201, noise_seed=141202, gate_seed=141203,
    )
    ident = backend.identity()
    fstore = FreeLifeStore(rt.subject_dir)
    if fstore.exists_db():
        st = fstore.open_for_resume(
            expected_backend_kind=backend.backend_kind, expected_is_formal=False,
            expected_identity=ident, expected_config=cfg,
        )
        mode = "resumed"
    else:
        snn = PlasticSNN(proto.snn, proto.seeds.snn_init)
        assoc = CenteredDeltaState.zeros(int(proto.snn.n_neurons), backend.hidden_size)
        st = fstore.init_new(
            run_id="r12_once_only_dual_proc", backend_kind=backend.backend_kind, is_formal=False,
            identity=ident, config=cfg, snn_arrays=snn.state_arrays(), assoc_arrays=_assoc_to_arrays(assoc),
            decode_rng_state=np.random.PCG64(141201).state,
            noise_rng_state=np.random.PCG64(141202).state,
            gate_rng_state=np.random.PCG64(141203).state,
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
    rt.store.bind_run_genesis_nonce(str(st["run_id"]), str(st["run_genesis_nonce"]))
    rt.store.set_state("effective_seeds_json", json.dumps({"decode_seed_init": 141201, "noise_seed_init": 141202, "gate_seed_init": 141203}))
    return {"mode": mode, "run_id": str(st["run_id"])}


def _feed(rt: IslandInternetRuntime, title: str, text: str, url: str, *, expires_utc: str = "") -> dict[str, Any]:
    diff_s, diff_sum = compute_text_diff(None, text)
    return rt._record_and_optionally_perceive(
        lane="subject", action_kind="open_url", snap_id=None,
        snap={"diff_status": diff_s, "diff_summary": diff_sum},
        url=url, title=title, full_text=text, scroll_offset=0, viewport_chars=100,
        selected={"url": url, "title": title}, unselected_candidates=[], note="r12_once",
        per_gen_wall_sec=30.0, expires_utc=expires_utc,
    )


def _snap(rt: IslandInternetRuntime) -> dict[str, Any]:
    rn = rt._runner
    assert rn is not None and rt._free_store is not None
    gate_closed = int(rt._free_store.conn.execute("SELECT COUNT(*) FROM timeline WHERE event_kind='gate_closed'").fetchone()[0])
    utt_n = int(rt._free_store.conn.execute("SELECT COUNT(*) FROM utterances").fetchone()[0])
    mo_rows = [
        {"output_id": int(r["output_id"]), "gen_seq": int(r["gen_seq"]), "scope_run_id": (json.loads(r["context_scope_json"] or "{}")).get("run_id")}
        for r in rt.store.conn.execute("SELECT output_id, gen_seq, context_scope_json FROM model_outputs ORDER BY output_id ASC").fetchall()
    ]
    exp_rows = [
        {"exp_id": int(r["exp_id"]), "lane": str(r["lane"]), "title": str(r["title"]), "consumed": int(r["consumed_by_subject"]), "note": str(r["note"])}
        for r in rt.store.conn.execute("SELECT exp_id, lane, title, consumed_by_subject, note FROM experience_events ORDER BY exp_id ASC").fetchall()
    ]
    pq_rows = [
        {"exp_id": int(r["original_exp_id"]), "status": str(r["status"]), "consumed_tokens": int(r["consumed_tokens"] or 0), "pause_reason": str(r["pause_reason"]), "span": [r["input_span_start_abs_pos"], r["input_span_end_abs_pos"]]}
        for r in rt.store.conn.execute("SELECT * FROM pending_subject_queue ORDER BY original_exp_id ASC").fetchall()
    ]
    return {
        "active_context_ids": list(rn.active_context_ids),
        "total_tokens_perceived": int(rn.total_tokens_perceived),
        "w_rec_sha": _arr_sha(rn.snn.w_rec),
        "m_mat_sha": _arr_sha(rn.assoc.m_mat),
        "nbar": float(rn.assoc.nbar),
        "episodes_written": int(rn.assoc.episodes_written),
        "decode_rng": rn.decode_rng.bit_generator.state,
        "noise_rng": rn.noise_rng.bit_generator.state,
        "gate_rng": rn.gate_rng.bit_generator.state,
        "exp_token_spans": list(rt._exp_token_spans),
        "decision_invocations": gate_closed + utt_n,
        "experience_events": exp_rows,
        "pending_queue": pq_rows,
        "model_outputs": mo_rows,
        "pause_requested": rt.store.get_state("pause_requested", "0"),
        "stop_requested": rt.store.get_state("stop_requested", "0"),
    }


def main() -> int:
    mode = sys.argv[1]  # uninterrupted | p1 | p2
    out_dir = Path(sys.argv[2]).resolve()
    home = out_dir / "home"
    proto = load_protocol()
    hdim = max(64, int(proto.snn.n_input_features))
    text_a = "ABCDEFGHIJ"  # 15 tok -> 4+4+4+3
    text_b = "123456"      # 11 tok

    rt = IslandInternetRuntime(home, rng_seed=1412999)
    pause_holder = {"armed": False, "fired": False}

    def _cb(call_idx: int, _ids: list[int]) -> None:
        if pause_holder["armed"] and not pause_holder["fired"] and call_idx == 1:
            pause_holder["fired"] = True
            rt.request_pause()

    be = _OnceOnlyComputeBackend(out_dir, hdim, on_chunk_cb=_cb)
    try:
        att = _attach(rt, be, chunk_size=4)
        if mode == "uninterrupted":
            _feed(rt, "甲", text_a, "https://www.tangshuang.net/r12a")
            _feed(rt, "乙", text_b, "https://www.tangshuang.net/r12b")
            res = {"mode": mode, "pid": os.getpid(), "attach": att, "chunks": be.chunk_log, "kv_rebuild_chunks": be.kv_rebuild_chunks, "snap": _snap(rt)}
        elif mode == "p1":
            pause_holder["armed"] = True
            # Page A pauses cleanly at 4/15; page B arrives ONCE while paused -> queued (zero compute!).
            ev_a = _feed(rt, "甲", text_a, "https://www.tangshuang.net/r12a")
            ev_b = _feed(rt, "乙", text_b, "https://www.tangshuang.net/r12b")
            # Expired & retracted arrivals while paused -> MUST be skipped on resume!
            ev_exp = _feed(rt, "过期页", "EXPIRE", "https://www.tangshuang.net/r12exp", expires_utc="2000-01-01T00:00:00Z")
            ev_ret = _feed(rt, "撤回页", "RETRACT", "https://www.tangshuang.net/r12ret")
            rt.store.conn.execute("UPDATE pending_subject_queue SET retracted=1 WHERE original_exp_id=?", (ev_ret["exp_id"],))
            rt.store.conn.commit()
            # Manual team diagnostic relay receipt -> MUST remain isolated!
            rf = out_dir / "manual_relay.json"
            rf.write_text(json.dumps({
                "task_id": "R12-MANUAL-DIAG",
                "origin": "research_team_manual_relay",
                "original_request_verbatim": "只读核查",
                "executor": "manual_window",
                "article": {"title": "测试页", "url": "https://www.tangshuang.net/r12m"},
                "sources": [],
                "findings": {"target_comment": "c1", "target_author": "a", "target_text": "t", "reply_found": False, "uncertainties": []},
            }, ensure_ascii=False), encoding="utf-8")
            relay_res = rt.ingest_relay_receipt(rf)
            res = {
                "mode": mode, "pid": os.getpid(), "attach": att,
                "ev_a": ev_a, "ev_b": ev_b, "ev_exp": ev_exp, "ev_ret": ev_ret, "relay": relay_res,
                "chunks": be.chunk_log, "kv_rebuild_chunks": be.kv_rebuild_chunks,
                "health_while_paused": compute_health_from_home(home, process_alive=True),
                "snap": _snap(rt),
            }
        elif mode == "p2":
            assert att["mode"] == "resumed"
            # Pause persists across restart!
            blocked = rt.drain_pending_subject_queue()
            assert blocked["status"] == "blocked_by_user_control:pause", blocked
            # Clear pause WITHOUT resuming yet -> MUST show awaiting_resume_after_control (alarm=False!)
            rt.clear_pause()
            health_before_resume = compute_health_from_home(home, process_alive=True)
            # Resume with NO new input! Serves A (4->15) then B (exp_id=2) ONCE; skips expired/retracted!
            qd = rt.drain_pending_subject_queue()
            health_after_resume = compute_health_from_home(home, process_alive=True)
            res = {
                "mode": mode, "pid": os.getpid(), "attach": att,
                "blocked_while_paused": blocked,
                "health_before_resume": health_before_resume,
                "qd": qd,
                "health_after_resume": health_after_resume,
                "chunks": be.chunk_log, "kv_rebuild_chunks": be.kv_rebuild_chunks,
                "snap": _snap(rt),
            }
        else:
            raise ValueError(mode)
        print(json.dumps(res, ensure_ascii=False))
        return 0
    finally:
        rt.close()


if __name__ == "__main__":
    raise SystemExit(main())
