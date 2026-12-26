"""Isolated cross-process worker for r10 engineering verification (zero real model weights)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
R14_ROOT = PKG.parent
FREE_ROOT = R14_ROOT / "island_free_life"
SNN_ROOT = R14_ROOT / "snn_reentry"
for _p in (str(PKG), str(R14_ROOT), str(FREE_ROOT), str(SNN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runtime import IslandInternetRuntime  # type: ignore


class _FixedCacheStubBackend:
    """Deterministic stub simulating FormalYi9BInternetAdapter's fixed `_hf_cache` root contract."""

    backend_kind = "test_stub_cross_proc_non_formal"
    is_formal = False
    hidden_size = 16
    layer_index = 0
    model_max_ctx = 256
    stop_token_ids = (2,)

    def __init__(self, out_dir: Path) -> None:
        self.cache_root = out_dir.resolve() / "_hf_cache"
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self._hf_home = str(self.cache_root / "_hf_home")
        self._ident = {
            "backend_kind": self.backend_kind,
            "is_formal": False,
            "hidden_size": 16,
            "offline_env": {"HF_HOME": self._hf_home},
        }

    def identity(self) -> dict:
        return dict(self._ident)

    def tokenize_raw(self, text: str) -> list[int]:
        return [10 + (ord(ch) % 20) for ch in text[:12]] or [10]

    def decode_tokens(self, ids: list[int]) -> str:
        return "".join(chr(65 + (i % 20)) for i in ids)

    def forward_chunk(self, token_ids: list[int], past_kv=None, mod_schedule=None):
        n_prev = 0 if past_kv is None else int(past_kv["len"])
        logits = np.zeros(32, dtype=np.float64)
        logits[10] = 1.0
        hiddens = np.ones((len(token_ids), 16), dtype=np.float64) * 0.25
        return {"len": n_prev + len(token_ids)}, logits, hiddens, []


def main() -> int:
    phase = sys.argv[1]
    out_dir = Path(sys.argv[2]).resolve()
    home = out_dir / "home"
    be = _FixedCacheStubBackend(out_dir)
    rt = IslandInternetRuntime(home, rng_seed=1410999)
    try:
        att = rt.attach_subject(be, enable_layer18_mod=False)
        if phase == "phase1":
            # Enqueue a real perception event and pause mid-way (simulated cursor 2/6)
            eid = rt.store.record_experience(
                lane="subject", action_kind="open_url", snapshot_id=None,
                url="https://www.tangshuang.net/xp", title="跨进程页",
                scroll_offset=0, viewport_chars=6, total_chars=6, visible_text="abcdef",
                selected={}, unselected_candidates=[], change_status="new", diff_summary="",
                consumed_by_subject=False, note="xp1",
            )
            rt.store.enqueue_pending_subject(
                original_exp_id=eid, action_kind="open_url", title="跨进程页", perception_text="来源：跨进程页\nabcdef",
            )
            rt.store.conn.execute(
                "UPDATE pending_subject_queue SET status='partial_pending', consumed_tokens=2, total_tokens=6, pause_reason='machine_wall_limit' WHERE original_exp_id=?",
                (eid,),
            )
            rt.store.conn.commit()
            rt._free_store.enqueue_event(event_id=f"web_exp_{eid}", text="来源：跨进程页\nabcdef", label="open_url", source_file="xp")
            rt._free_store.conn.execute(
                "UPDATE external_events SET status='in_progress', consumed_tokens=2, total_tokens=6 WHERE event_id=?",
                (f"web_exp_{eid}",),
            )
            rt._free_store.conn.commit()
            print(json.dumps({
                "phase": "phase1",
                "pid": os.getpid(),
                "mode": att["mode"],
                "run_id": att["run_id"],
                "hf_home": be._hf_home,
                "exp_id": eid,
                "cursor": [2, 6],
            }, ensure_ascii=False))
        elif phase == "phase2":
            # Verify true cross-process resume succeeded with identical fixed cache root!
            assert att["mode"] == "resumed", f"expected resumed, got {att['mode']}"
            # Simulate resuming cursor 2->6 inside stub runner, completing consumption cleanly
            row = rt.store.conn.execute("SELECT original_exp_id, consumed_tokens, total_tokens, status FROM pending_subject_queue").fetchone()
            assert row is not None and row["status"] == "partial_pending" and int(row["consumed_tokens"]) == 2
            eid = int(row["original_exp_id"])
            rt._free_store.conn.execute(
                "UPDATE external_events SET status='consumed', consumed_tokens=6, total_tokens=6 WHERE event_id=?",
                (f"web_exp_{eid}",),
            )
            rt._free_store.conn.commit()
            qd = rt.drain_pending_subject_queue()
            print(json.dumps({
                "phase": "phase2",
                "pid": os.getpid(),
                "mode": att["mode"],
                "run_id": att["run_id"],
                "hf_home": be._hf_home,
                "reconciled_exp_ids": qd["reconciled_exp_ids"],
                "drain_status": qd["status"],
            }, ensure_ascii=False))
        else:
            raise ValueError(phase)
        return 0
    finally:
        rt.close()


if __name__ == "__main__":
    raise SystemExit(main())
