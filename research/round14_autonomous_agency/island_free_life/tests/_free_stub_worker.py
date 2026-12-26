"""Test-only CPU tiny PyTorch worker for TRUE separate OS subprocess tests (NOT 9B, never wired to CLI)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from cli import _run_loop  # type: ignore
from free_engine import (  # type: ignore
    FreeLifeRunner,
    FreeLifeStore,
    SAMPLING_NATIVE,
    _assoc_to_arrays,
    make_free_config,
)
from scene_memory import CenteredDeltaState, PlasticSNN, make_shared_context  # type: ignore

STUB_KIND = "test_cpu_tiny_not_9b"


class _CausalAttnBlock(nn.Module):
    def __init__(self, hidden: int, scale: float) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)
        with torch.no_grad():
            g = torch.Generator().manual_seed(int(scale * 100))
            self.proj.weight.copy_(torch.randn(hidden, hidden, generator=g) * 0.25)

    def forward(self, x: torch.Tensor, prev_sum: torch.Tensor, prev_len: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        csum = torch.cumsum(x, dim=1) + prev_sum
        lens = torch.arange(prev_len + 1, prev_len + x.shape[1] + 1, device=x.device, dtype=x.dtype).view(1, -1, 1)
        cmean = csum / lens
        h = x + torch.tanh(self.proj(cmean))
        return h, csum[:, -1:, :], prev_len + x.shape[1]


class _TinyHistoryModel(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16) -> None:
        super().__init__()
        self.vocab = vocab
        self.hidden = hidden
        self.embed = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([_CausalAttnBlock(hidden, 1.0), _CausalAttnBlock(hidden, 2.0)])
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        with torch.no_grad():
            g = torch.Generator().manual_seed(77)
            self.embed.weight.copy_(torch.randn(vocab, hidden, generator=g))
            self.lm_head.weight.copy_(torch.randn(vocab, hidden, generator=g) * 0.8)

    def forward(self, input_ids: torch.Tensor, past_key_values=None, use_cache: bool = True):
        if past_key_values is None:
            psums = [torch.zeros((1, 1, self.hidden), dtype=torch.float32) for _ in self.layers]
            plen = 0
        else:
            psums = past_key_values["sums"]
            plen = int(past_key_values["len"])
        h = self.embed(input_ids).to(torch.float32)
        new_sums = []
        new_len = plen
        for i, blk in enumerate(self.layers):
            h, ns, new_len = blk(h, psums[i], plen)
            new_sums.append(ns)
        logits = self.lm_head(h)
        new_kv = {"sums": new_sums, "len": new_len} if use_cache else None
        return SimpleNamespace(logits=logits, past_key_values=new_kv)


class TinyBackend:
    def __init__(self, vocab: int = 32, hidden: int = 16) -> None:
        self.torch = torch
        self.device = "cpu"
        self.hidden_size = hidden
        self.layer_index = 1
        self.stop_token_ids = (2,)
        self.model = _TinyHistoryModel(vocab, hidden).eval()
        self.layers = self.model.layers
        self.identity_info = {
            "is_formal": False,
            "kind": STUB_KIND,
            "hidden_size": hidden,
            "num_hidden_layers": 2,
            "vocab_size": vocab,
            "files_sha256": {"tiny.pt": "abc123"},
        }

    def tokenize_raw(self, text: str) -> list[int]:
        return [3 + (b % 28) for b in text.encode("utf-8")]

    def decode_tokens(self, ids: list[int]) -> str:
        return "".join(f"<{int(i)}>" for i in ids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("full_mod", "pause_after_mod", "resume_mod", "queue_pause", "queue_resume"))
    ap.add_argument("--home", type=Path, required=True)
    ap.add_argument("--cut-tokens", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7001)
    args = ap.parse_args()

    b = TinyBackend()
    proto, maps = make_shared_context(b.hidden_size)
    cfg = make_free_config(
        backend_kind=STUB_KIND,
        sampling_mode=SAMPLING_NATIVE,
        model_max_ctx=512,
        chunk_size=4,
        layer_index=1,
        proto=proto,
        maps=maps,
        enable_layer18_mod=True,
        decode_seed=args.seed,
        noise_seed=args.seed + 1,
        gate_seed=args.seed + 2,
        noise_sigma=0.12,
    )
    store = FreeLifeStore(args.home)

    if args.action in ("full_mod", "pause_after_mod"):
        snn0 = PlasticSNN(proto.snn, proto.seeds.snn_init)
        assoc0 = CenteredDeltaState.zeros(proto.snn.n_neurons, b.hidden_size)
        st = store.init_new(
            run_id=f"test_{args.action}",
            backend_kind=STUB_KIND,
            is_formal=False,
            identity=b.identity_info,
            config=cfg,
            snn_arrays=snn0.state_arrays(),
            assoc_arrays=_assoc_to_arrays(assoc0),
            decode_rng_state=np.random.Generator(np.random.PCG64(args.seed)).bit_generator.state,
            noise_rng_state=np.random.Generator(np.random.PCG64(args.seed + 1)).bit_generator.state,
            gate_rng_state=np.random.Generator(np.random.PCG64(args.seed + 2)).bit_generator.state,
        )
        try:
            r = FreeLifeRunner(store, b, proto, maps, st)
            # Two facts so the SECOND fact genuinely triggers NON-ZERO layer-18 modulation!
            r.perceive_external_text("晨雾木桩潮水", label="fact_1", event_id="f1")
            r.perceive_external_text("铁环蓝铁桶船笛", label="fact_2", event_id="f2")
            if args.action == "full_mod":
                g = r.generate_until_eos_or_boundary(decision_source="event_opportunity_with_spikes")
            else:
                g = r.generate_until_eos_or_boundary(
                    decision_source="event_opportunity_with_spikes",
                    external_interrupt_cb=lambda n: "paused_by_user" if n >= args.cut_tokens else None,
                )
            print(json.dumps({"ok": True, "action": args.action, "fin": g["finish_reason"], "tokens": len(g["output_token_ids"])}))
        finally:
            store.close()
    elif args.action == "resume_mod":
        st = store.open_for_resume(
            expected_backend_kind=STUB_KIND,
            expected_is_formal=False,
            expected_identity=b.identity_info,
            expected_config=cfg,
        )
        try:
            r = FreeLifeRunner(store, b, proto, maps, st)
            g = r.generate_until_eos_or_boundary(decision_source="resumed_pending")
            print(json.dumps({"ok": True, "action": args.action, "fin": g["finish_reason"], "resumed": g["resumed_from_pause"], "tokens": len(g["output_token_ids"])}))
        finally:
            store.close()
    elif args.action == "queue_pause":
        snn0 = PlasticSNN(proto.snn, proto.seeds.snn_init)
        assoc0 = CenteredDeltaState.zeros(proto.snn.n_neurons, b.hidden_size)
        st = store.init_new(
            run_id="test_queue_3",
            backend_kind=STUB_KIND,
            is_formal=False,
            identity=b.identity_info,
            config=cfg,
            snn_arrays=snn0.state_arrays(),
            assoc_arrays=_assoc_to_arrays(assoc0),
            decode_rng_state=np.random.Generator(np.random.PCG64(args.seed)).bit_generator.state,
            noise_rng_state=np.random.Generator(np.random.PCG64(args.seed + 1)).bit_generator.state,
            gate_rng_state=np.random.Generator(np.random.PCG64(args.seed + 2)).bit_generator.state,
        )
        try:
            store.stage_inbox_event_files()
            r = FreeLifeRunner(store, b, proto, maps, st)
            ev1 = store.fetch_next_unconsumed_event()
            assert ev1 is not None
            r.perceive_external_event_row(ev1)
            # Simulate pause right after consuming event 1; events 2 & 3 MUST remain pending!
            r.run_state = "paused_by_user"
            r._checkpoint()
            print(json.dumps({"ok": True, "consumed_1": ev1["event_id"]}))
        finally:
            store.close()
    elif args.action == "queue_resume":
        st = store.open_for_resume(
            expected_backend_kind=STUB_KIND,
            expected_is_formal=False,
            expected_identity=b.identity_info,
            expected_config=cfg,
        )
        try:
            r = FreeLifeRunner(store, b, proto, maps, st)
            consumed = []
            while True:
                store.stage_inbox_event_files()
                ev = store.fetch_next_unconsumed_event()
                if ev is None:
                    break
                pr = r.perceive_external_event_row(ev)
                assert pr["ok"]
                consumed.append(ev["event_id"])
            print(json.dumps({"ok": True, "consumed_rest": consumed}))
        finally:
            store.close()


if __name__ == "__main__":
    main()
